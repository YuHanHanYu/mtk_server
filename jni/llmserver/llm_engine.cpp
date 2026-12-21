#include "llm_engine.h"

#include "common/dump.h"
#include "common/logging.h"
#include "mtk_llm.h"
#include "utils/NPUWareUtilsLib.h"
#include "utils/config_parser.h"
#include "utils/utils.h"

#include <algorithm>
#include <cmath>

namespace llmserver {
namespace {

SharedWeightsHandle* gSharedWeightsHandle = nullptr;

} // namespace

LlmEngine::LlmEngine() = default;

LlmEngine::~LlmEngine() {
    release();
}

bool LlmEngine::init(const EngineConfig& config, std::string* error) {
    std::lock_guard<std::mutex> lock(mutex_);
    releaseLocked();
    config_ = config;
    config_.kvCacheSlots = config_.kvCacheSlots < 1 ? 1 : std::min<size_t>(config_.kvCacheSlots, 8);
    modelOpt_ = {};
    runtimeOpt_ = {};

    if (config_.configFile.empty()) {
        if (error)
            *error = "config_file is required";
        return false;
    }

    utils::YamlConfigParser configParser(config_.configFile);
    configParser.parse(modelOpt_, runtimeOpt_);

    const bool useSharedWeights =
        config_.preloadSharedWeights
        || (!runtimeOpt_.sharedWeightsFiles.empty() && config_.kvCacheSlots > 1);
    if (useSharedWeights && gSharedWeightsHandle == nullptr) {
        mtk_llm_shared_weights_preload(&gSharedWeightsHandle, runtimeOpt_);
    }
    if (useSharedWeights) {
        LOG(INFO) << "llmserver using shared model weights across KV cache lanes";
    }

    tokenizer_ = prepareTokenizer();
    cacheLanes_.resize(config_.kvCacheSlots);
    for (size_t i = 0; i < cacheLanes_.size(); ++i) {
        auto& lane = cacheLanes_[i];
        if (!mtk_llm_init(&lane.runtime, modelOpt_, runtimeOpt_, gSharedWeightsHandle)) {
            lane.runtime = nullptr;
            if (error)
                *error = "mtk_llm_init failed for KV cache lane " + std::to_string(i);
            releaseLocked();
            return false;
        }
    }

    runtime_ = cacheLanes_.front().runtime;
    currentLane_ = std::numeric_limits<size_t>::max();
    useCounter_ = 0;
    currentSessionId_.clear();
    LOG(INFO) << "llmserver initialized model " << config_.model
              << ", vocab size: " << tokenizer_->vocabSize()
              << ", kv_cache_slots=" << cacheLanes_.size();
    return true;
}

LlmEngine::TokenizerUPtr LlmEngine::prepareTokenizer() {
    auto tokenizer =
        mtk::TokenizerFactory().create(runtimeOpt_.tokenizerPath, runtimeOpt_.tokenizerRegex);
    const auto& specialTokens = runtimeOpt_.specialTokens;
    if (specialTokens.addBos)
        tokenizer->enableBosToken(specialTokens.bosId);
    return tokenizer;
}

LlmEngine::TokenType LlmEngine::digestPrompt(const std::vector<TokenType>& inputTokens,
                                             size_t modelTokenSize, size_t& promptTokens) {
    void* lastLogits = nullptr;
    const auto logitsType = modelOpt_.modelOutputType;
    const auto inputTokenCount = inputTokens.size();
    size_t inputTokenIndex = 0;
    const auto inpBeginIt = inputTokens.cbegin();

    const auto startTokenIndex = mtk_llm_get_token_index(runtime_);
    const bool useCacheComp = mtk_llm_is_enabled_cache_eviction(runtime_);
    if (!useCacheComp && startTokenIndex + inputTokenCount > modelOpt_.cacheSize) {
        LOG(WARN) << "Prompt length may overflow cache: start=" << startTokenIndex
                  << ", prompt=" << inputTokenCount << ", cache=" << modelOpt_.cacheSize;
    }

    while (inputTokenIndex < inputTokenCount) {
        SET_DUMP_INDEX(inferenceStep_++);
        const size_t numInputTokenLeft = inputTokenCount - inputTokenIndex;
        const size_t remainder = numInputTokenLeft % modelTokenSize;
        const size_t numNewTok = remainder ? remainder : modelTokenSize;
        const auto tokIdxStart = inputTokenIndex;
        const auto tokIdxEnd = tokIdxStart + numNewTok;
        const auto curInputTokens =
            std::vector<TokenType>(inpBeginIt + tokIdxStart, inpBeginIt + tokIdxEnd);
        const bool isLastPromptStep = inputTokenIndex + numNewTok >= inputTokenCount;
        const auto logitsKind = isLastPromptStep ? mtk::LogitsKind::LAST : mtk::LogitsKind::NONE;
        lastLogits = mtk_llm_inference_once(runtime_, curInputTokens, logitsKind);
        inputTokenIndex += numNewTok;
    }

    promptTokens = inputTokenCount;
    return utils::argmaxFrom16bitLogits(logitsType, lastLogits, tokenizer_->vocabSize());
}

LlmEngine::TokenType LlmEngine::digestPromptIncremental(const std::vector<TokenType>& inputTokens) {
    void* lastLogits = nullptr;
    for (size_t i = 0; i < inputTokens.size(); ++i) {
        SET_DUMP_INDEX(inferenceStep_++);
        const auto logitsKind =
            i + 1 == inputTokens.size() ? mtk::LogitsKind::LAST : mtk::LogitsKind::NONE;
        lastLogits = mtk_llm_inference_once(runtime_, {inputTokens[i]}, logitsKind);
    }
    return utils::argmaxFrom16bitLogits(
        modelOpt_.modelOutputType, lastLogits, tokenizer_->vocabSize());
}

LlmEngine::TokenType LlmEngine::autoregressiveStep(TokenType inputToken) {
    void* lastLogits = mtk_llm_inference_once(runtime_, {inputToken});
    return utils::argmaxFrom16bitLogits(
        modelOpt_.modelOutputType, lastLogits, tokenizer_->vocabSize());
}

bool LlmEngine::isStopToken(TokenType token) const {
    const auto& stopTokenSet = runtimeOpt_.specialTokens.stopToken;
    return stopTokenSet.find(token) != stopTokenSet.end();
}

size_t LlmEngine::commonPrefixLength(const std::vector<TokenType>& a,
                                     const std::vector<TokenType>& b) const {
    const size_t limit = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < limit && a[i] == b[i])
        ++i;
    return i;
}

bool LlmEngine::canFitCache(size_t startTokenIndex, size_t promptTokensToDigest,
                            size_t maxTokens) const {
    if (mtk_llm_is_enabled_cache_eviction(runtime_))
        return true;
    return startTokenIndex + promptTokensToDigest + maxTokens <= modelOpt_.cacheSize;
}

void LlmEngine::swapModel(size_t tokenSize) {
    mtk_llm_swap_model(runtime_, tokenSize);
    cacheLanes_[currentLane_].inGenMode = tokenSize == modelOpt_.genTokenBatchSize;
}

size_t LlmEngine::findLaneByKey(const std::string& cacheKey) const {
    if (cacheKey.empty())
        return std::numeric_limits<size_t>::max();
    for (size_t i = 0; i < cacheLanes_.size(); ++i) {
        if (cacheLanes_[i].valid && cacheLanes_[i].cacheKey == cacheKey)
            return i;
    }
    return std::numeric_limits<size_t>::max();
}

size_t LlmEngine::findBestLane(const std::vector<TokenType>& inputTokens, size_t minPrefix) const {
    size_t bestLane = std::numeric_limits<size_t>::max();
    size_t bestPrefix = minPrefix ? minPrefix - 1 : 0;
    for (size_t i = 0; i < cacheLanes_.size(); ++i) {
        const auto& lane = cacheLanes_[i];
        if (!lane.valid)
            continue;
        const size_t prefix = commonPrefixLength(lane.promptTokens, inputTokens);
        const bool moreRecent = bestLane != std::numeric_limits<size_t>::max()
                                && lane.lastUsed > cacheLanes_[bestLane].lastUsed;
        if (prefix >= minPrefix && (prefix > bestPrefix || (prefix == bestPrefix && moreRecent))) {
            bestLane = i;
            bestPrefix = prefix;
        }
    }
    return bestLane;
}

size_t LlmEngine::validLaneCount() const {
    size_t count = 0;
    for (const auto& lane : cacheLanes_)
        count += lane.valid ? 1 : 0;
    return count;
}

size_t LlmEngine::allocateLane(const std::string& cacheKey) const {
    if (!cacheKey.empty()) {
        const size_t matched = findLaneByKey(cacheKey);
        if (matched != std::numeric_limits<size_t>::max())
            return matched;
    }
    for (size_t i = 0; i < cacheLanes_.size(); ++i) {
        if (!cacheLanes_[i].valid)
            return i;
    }
    size_t victim = 0;
    for (size_t i = 1; i < cacheLanes_.size(); ++i) {
        if (cacheLanes_[i].lastUsed < cacheLanes_[victim].lastUsed)
            victim = i;
    }
    return victim;
}

void LlmEngine::invalidateLaneLocked(size_t laneIndex) {
    if (laneIndex >= cacheLanes_.size())
        return;
    auto& lane = cacheLanes_[laneIndex];
    lane.promptTokens.clear();
    lane.lastUsed = 0;
    lane.valid = false;
}

void LlmEngine::resetRuntimeLocked() {
    if (!runtime_)
        return;
    mtk_llm_reset(runtime_);
    if (modelOpt_.promptTokenBatchSize != modelOpt_.genTokenBatchSize) {
        mtk_llm_swap_model(runtime_, modelOpt_.promptTokenBatchSize);
    }
    if (currentLane_ != std::numeric_limits<size_t>::max()) {
        cacheLanes_[currentLane_].inGenMode = false;
    }
}

void LlmEngine::clearAllLanesLocked() {
    for (size_t i = 0; i < cacheLanes_.size(); ++i) {
        auto& lane = cacheLanes_[i];
        invalidateLaneLocked(i);
        lane.cacheKey.clear();
        lane.inGenMode = false;
        runtime_ = lane.runtime;
        currentLane_ = i;
        resetRuntimeLocked();
    }
    currentLane_ = std::numeric_limits<size_t>::max();
    runtime_ = cacheLanes_.empty() ? nullptr : cacheLanes_.front().runtime;
}

GenerateResult LlmEngine::generate(const GenerateRequest& request, const TokenCallback& onToken,
                                   std::string* error) {
    std::lock_guard<std::mutex> lock(mutex_);
    GenerateResult result;
    if (!runtime_ || !tokenizer_) {
        if (error)
            *error = "engine is not initialized";
        return result;
    }

    std::string prompt = request.prompt;
    if (request.applyPreformatter && !config_.preformatter.empty()) {
        if (!utils::addPreformatter(config_.preformatter, prompt)) {
            LOG(WARN) << "Invalid preformatter: " << config_.preformatter;
        }
    }

    auto inputTokens = tokenizer_->tokenize(prompt);
    if (inputTokens.empty()) {
        if (error)
            *error = "empty prompt after tokenization";
        return result;
    }

    const bool keepCache = request.keepKvCache || config_.keepKvCache;
    const bool sessionChanged =
        !request.sessionId.empty() && request.sessionId != currentSessionId_;
    size_t maxTokens = request.maxTokens ? request.maxTokens : config_.maxTokens;

    constexpr size_t kMinReusablePrefixTokens = 32;
    const std::string requestedCacheKey = request.cacheKey;
    if (sessionChanged)
        clearAllLanesLocked();

    size_t laneIndex = std::numeric_limits<size_t>::max();
    size_t reusedTokens = 0;
    bool cacheHit = false;

    if (!requestedCacheKey.empty()) {
        laneIndex = findLaneByKey(requestedCacheKey);
        if (laneIndex != std::numeric_limits<size_t>::max() && keepCache && !request.reset) {
            reusedTokens = commonPrefixLength(cacheLanes_[laneIndex].promptTokens, inputTokens);
            cacheHit = reusedTokens >= kMinReusablePrefixTokens;
        }
    }
    if (laneIndex == std::numeric_limits<size_t>::max() && keepCache && !request.reset
        && requestedCacheKey.empty()) {
        laneIndex = findBestLane(inputTokens, kMinReusablePrefixTokens);
        if (laneIndex != std::numeric_limits<size_t>::max()) {
            reusedTokens = commonPrefixLength(cacheLanes_[laneIndex].promptTokens, inputTokens);
            cacheHit = reusedTokens >= kMinReusablePrefixTokens;
        } else if (validLaneCount() < cacheLanes_.size()) {
            laneIndex = allocateLane(requestedCacheKey);
        }
    }
    if (laneIndex == std::numeric_limits<size_t>::max()) {
        laneIndex = allocateLane(requestedCacheKey);
    }
    if (cacheHit && reusedTokens >= inputTokens.size() && !inputTokens.empty()) {
        reusedTokens = inputTokens.size() - 1;
    }

    runtime_ = cacheLanes_[laneIndex].runtime;
    currentLane_ = laneIndex;
    if (cacheHit) {
        const size_t tokenIndex = mtk_llm_get_token_index(runtime_);
        if (tokenIndex > reusedTokens) {
            mtk_llm_rollback(runtime_, tokenIndex - reusedTokens);
        }
    } else {
        resetRuntimeLocked();
    }

    std::vector<TokenType> promptTokens(inputTokens.begin() + reusedTokens, inputTokens.end());
    if (!cacheHit
        || !canFitCache(mtk_llm_get_token_index(runtime_), promptTokens.size(), maxTokens)) {
        if (cacheHit) {
            LOG(WARN) << "llmserver cache hit exceeds budget, reset cache: lane=" << laneIndex
                      << ", start=" << mtk_llm_get_token_index(runtime_)
                      << ", suffix_tokens=" << promptTokens.size() << ", max_tokens=" << maxTokens
                      << ", cache_size=" << modelOpt_.cacheSize;
        }
        resetRuntimeLocked();
        invalidateLaneLocked(laneIndex);
        cacheHit = false;
        reusedTokens = 0;
        promptTokens = inputTokens;
    }
    if (!request.sessionId.empty())
        currentSessionId_ = request.sessionId;

    auto& lane = cacheLanes_[laneIndex];
    if (!mtk_llm_is_enabled_cache_eviction(runtime_)) {
        const size_t currentTokenIndex = mtk_llm_get_token_index(runtime_);
        if (currentTokenIndex + promptTokens.size() >= modelOpt_.cacheSize) {
            invalidateLaneLocked(laneIndex);
            if (error)
                *error = "prompt exceeds cache budget";
            return result;
        }
        const size_t available = modelOpt_.cacheSize - currentTokenIndex - promptTokens.size();
        if (maxTokens > available) {
            LOG(WARN) << "llmserver clamp max_tokens from " << maxTokens << " to " << available
                      << " to keep token_index <= " << modelOpt_.cacheSize;
            maxTokens = available;
        }
    }

    const bool incrementalHit =
        cacheHit && modelOpt_.genTokenBatchSize == 1
        && (cacheLanes_[laneIndex].inGenMode || modelOpt_.promptTokenBatchSize == 1);
    const size_t startTokenIndex = mtk_llm_get_token_index(runtime_);
    LOG(INFO) << "llmserver cache " << (cacheHit ? "hit" : "miss") << ": lane=" << laneIndex
              << ", cache_key=" << (requestedCacheKey.empty() ? "auto" : requestedCacheKey)
              << ", prompt_tokens=" << inputTokens.size() << ", reused_tokens=" << reusedTokens
              << ", digest_tokens=" << promptTokens.size()
              << ", start_token_index=" << startTokenIndex << ", cache_size=" << modelOpt_.cacheSize
              << ", digest_mode=" << (incrementalHit ? "gen_incremental" : "prompt_batch");
    result.cacheHit = cacheHit;
    result.cacheLane = laneIndex;
    result.reusedTokens = reusedTokens;

    const size_t stablePrefix = inputTokens.size() > 1 ? inputTokens.size() - 1 : 0;
    lane.valid = keepCache && stablePrefix > 0;
    lane.lastUsed = ++useCounter_;
    if (lane.valid) {
        lane.promptTokens.assign(inputTokens.begin(), inputTokens.begin() + stablePrefix);
        lane.cacheKey = requestedCacheKey;
    }

    TokenType outputToken = 0;
    if (incrementalHit) {
        outputToken = digestPromptIncremental(promptTokens);
    } else {
        if (cacheLanes_[laneIndex].inGenMode)
            swapModel(modelOpt_.promptTokenBatchSize);
        size_t digestedPromptTokens = 0;
        outputToken =
            digestPrompt(promptTokens, modelOpt_.promptTokenBatchSize, digestedPromptTokens);
        if (modelOpt_.promptTokenBatchSize != modelOpt_.genTokenBatchSize) {
            swapModel(modelOpt_.genTokenBatchSize);
        }
    }
    result.promptTokens = inputTokens.size();

    const size_t maxTokenLength = modelOpt_.maxTokenLength;
    utils::UTF8CharResolver utf8Resolver;
    std::string first = tokenizer_->detokenize(outputToken);
    result.text += first;
    if (onToken && !first.empty() && !onToken(first))
        return result;

    size_t genTokCount = 0;
    while (genTokCount < maxTokens && mtk_llm_get_token_index(runtime_) < maxTokenLength) {
        if (!mtk_llm_is_enabled_cache_eviction(runtime_)
            && mtk_llm_get_token_index(runtime_) >= modelOpt_.cacheSize) {
            break;
        }
        SET_DUMP_INDEX(inferenceStep_++);
        outputToken = autoregressiveStep(outputToken);
        result.completionTokens++;
        genTokCount++;
        if (isStopToken(outputToken))
            break;

        const std::string tokStr = tokenizer_->detokenize(outputToken);
        if (utf8Resolver.addBytes(tokStr)) {
            const auto resolved = utf8Resolver.getResolvedStr();
            result.text += resolved;
            if (onToken && !resolved.empty() && !onToken(resolved))
                break;
        }
    }

    result.tokenIndex = mtk_llm_get_token_index(runtime_);
    LOG(INFO) << "llmserver generation done: lane=" << laneIndex
              << ", prompt_tokens=" << result.promptTokens
              << ", completion_tokens=" << result.completionTokens
              << ", token_index=" << result.tokenIndex << ", response_len=" << result.text.size();
    return result;
}

void LlmEngine::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    clearAllLanesLocked();
}

void LlmEngine::release() {
    std::lock_guard<std::mutex> lock(mutex_);
    releaseLocked();
}

void LlmEngine::releaseLocked() {
    for (auto& lane : cacheLanes_) {
        if (lane.runtime) {
            mtk_llm_release(lane.runtime);
            lane.runtime = nullptr;
        }
    }
    cacheLanes_.clear();
    runtime_ = nullptr;
    tokenizer_.reset();
    currentSessionId_.clear();
    if (gSharedWeightsHandle) {
        mtk_llm_shared_weights_release_handle(gSharedWeightsHandle);
        gSharedWeightsHandle = nullptr;
    }
}

} // namespace llmserver
