# MTK LLM 构建与 Magnus 部署

本目录提供 MTK LLM runtime、tokenizer、OpenAI 兼容推理服务和测试 runner 的 NDK 构建脚本。

`build_and_push_magnus.sh` 用于从当前源码目录完整重建 9 个共享库，并覆盖推送到 Magnus 的 `libs` 目录。

## 前置条件

- macOS 或 Linux 主机
- 已安装 Android NDK，`ndk-build` 可直接执行
- 已安装 `adb`，设备已连接并授权
- 设备端 `sha256sum` 可用
- 当前用户有权限写入目标设备目录

确认环境：

```sh
ndk-build --version
adb devices
adb get-state
```

`adb devices` 输出中应存在状态为 `device` 的设备。

## 快速开始

进入项目目录：

```sh
cd /Users/hanyu/Documents/sbc/mtk_v0606/llm_cmdline_tool
```

构建标准 Neuron backend，并推送到默认 Magnus 目录：

```sh
./build_and_push_magnus.sh
```

默认目标目录：

```text
/data/local/tmp/magnus_mandarin_multimodal_max_basic_android_aarch64_v0.3.29.1/libs
```

构建 USDK backend：

```sh
./build_and_push_magnus.sh --usdk
```

指定另一个设备目录：

```sh
./build_and_push_magnus.sh --target /data/local/tmp/other_package/libs
```

通过环境变量指定目标目录：

```sh
PHONE_LIBS_PATH=/data/local/tmp/other_package/libs \
  ./build_and_push_magnus.sh
```

指定其他 adb 可执行文件：

```sh
ADB=/path/to/adb ./build_and_push_magnus.sh
```

查看帮助：

```sh
./build_and_push_magnus.sh --help
```

## 设备端启动与验证

共享库推送完成后，需要从 Magnus 根目录执行设备端的启动脚本，验证动态库加载、模型初始化和 HTTP 服务是否正常。

设备端测试目录：

```text
/data/local/tmp/magnus_mandarin_multimodal_max_basic_android_aarch64_v0.3.29.1
```

`test_magnus.sh` 的内容是：

```sh
export LD_LIBRARY_PATH=$PWD/libs

./tools/test_magnus_llm -p ./ -n "llm"
```

该脚本会把当前包的 `libs` 目录加入动态库搜索路径，然后启动名为 `llm` 的 Magnus 测试任务。

### 启动服务

从主机执行：

```sh
adb shell 'cd /data/local/tmp/magnus_mandarin_multimodal_max_basic_android_aarch64_v0.3.29.1 && ./test_magnus.sh'
```

该命令以前台方式运行，执行后终端会停留在服务进程中。

正常启动时应看到：

```text
MagnusTaskCreate llmserver task
Initialized HuggingFace tokenizer.
llmserver initialized model qwen3-1.7b-mt8391, vocab size: 151669
llmserver HTTP listening on 0.0.0.0:12081
MagnusTaskCreate llmserver task return
```

看到 `llmserver HTTP listening on 0.0.0.0:12081` 表示以下环节均已通过：

- `libllmserver.so` 加载成功
- `libmtk_llm.so` 加载成功
- tokenizer 及其依赖库加载成功
- 模型初始化成功
- HTTP 推理服务开始监听

### 健康检查

另开一个主机终端，设置端口转发：

```sh
adb forward tcp:12081 tcp:12081
```

请求健康接口：

```sh
curl -sS http://127.0.0.1:12081/health
```

正常返回：

```json
{"status":"ok"}
```

查询模型列表：

```sh
curl -sS http://127.0.0.1:12081/v1/models
```

返回结果中应包含：

```text
qwen3-1.7b-mt8391
```

### 停止服务

如果 `test_magnus.sh` 正在前台运行，在对应终端按 `Ctrl+C`。

也可以通过设备进程停止：

```sh
adb shell pidof test_magnus_llm
adb shell kill <PID>
```

停止后移除主机端口转发：

```sh
adb forward --remove tcp:12081
```

### 检查端口状态

确认设备是否正在监听：

```sh
adb shell toybox netstat -ltn | grep 12081
```

正常时可以看到类似：

```text
tcp 0 0 0.0.0.0:12081 0.0.0.0:* LISTEN
```

如果端口已被旧实例占用，先停止旧的 `test_magnus_llm` 进程，再重新启动脚本。

### 常见启动错误

如果提示某个库不存在，确认 9 个 `.so` 都位于设备上的 `libs` 目录，并且启动命令使用的是包根目录，使 `LD_LIBRARY_PATH=$PWD/libs` 能解析到正确路径。

如果出现符号缺失或 backend 初始化失败，确认 `libllmserver.so` 和 `libmtk_llm.so` 来自同一轮构建，并确认标准或 USDK backend 与设备上的 Neuron runtime 匹配。切换 backend 后应重新执行完整构建和推送。

## 标准 backend 与 USDK backend

两种模式生成的 9 个共享库文件名相同，但 `libmtk_llm.so` 的内容不同。

| 项目 | 标准模式 | USDK 模式 |
|---|---|---|
| 编译宏 | 无 | `USE_USDK_BACKEND` |
| NPU executor | `NeuronExecutor` | `NeuronUsdkExecutor` |
| NPU 接口 | Neuron Runtime API | USDK / Neuron Adapter API |
| 内存分配 | `DmaBufferAllocator` | `AhwBufferAllocator` |
| 命令 | `./build_and_push_magnus.sh` | `./build_and_push_magnus.sh --usdk` |

两种模式的 `libmtk_llm.so` 不能混用。切换 backend 时必须重新编译，脚本会自动删除中间对象，避免复用另一种 backend 的旧 `.o` 文件。

## 构建产物

最终共享库输出目录：

```text
libs/arm64-v8a/
```

完整运行集包含以下 9 个 `.so`：

```text
libc++_shared.so
libcommon.so
libhf-tokenizer.so
libllmserver.so
libmtk_llm.so
libre2.so
libsentencepiece.so
libtokenizer.so
libyaml-cpp.so
```

其中从源码编译的 4 个库：

```text
libcommon.so
libtokenizer.so
libmtk_llm.so
libllmserver.so
```

预编译或 Android NDK 提供的 5 个库：

```text
libc++_shared.so
libhf-tokenizer.so
libre2.so
libsentencepiece.so
libyaml-cpp.so
```

目录中还会生成以下 runner：

```text
main
main_batch_gen
main_medusa
main_server
main_spec_dec
main_tree_spec_dec_plus
```

## 脚本执行流程

`build_and_push_magnus.sh` 按以下顺序执行：

1. 删除旧的 `obj/local` 和 `libs/arm64-v8a`。
2. 从源码编译 `libcommon.so`。
3. 编译 `libtokenizer.so` 及其预编译依赖。
4. 更新 `jni/prebuilt` 中的 tokenizer 库和头文件。
5. 编译标准或 USDK 版本的 `libmtk_llm.so`。
6. 执行默认 `ndk-build -j8`，生成 `libllmserver.so` 和 runner。
7. 检查最终目录是否完整存在 9 个 `.so`。
8. 检查 adb 设备连接并创建目标目录。
9. 覆盖推送 9 个 `.so`。
10. 设置远端文件权限为 `755`。
11. 比较本地和远端 SHA-256，任何不一致都会退出并报错。

脚本会删除 `libs/arm64-v8a`，该目录被视为可重新生成的构建输出目录。

## 9 个共享库的依赖关系

`libllmserver.so` 的主要依赖关系：

```text
libllmserver.so
├── libmtk_llm.so
├── libcommon.so
├── libyaml-cpp.so
├── libc++_shared.so
└── libtokenizer.so
    ├── libhf-tokenizer.so
    ├── libre2.so
    └── libsentencepiece.so
```

Android 系统库如 `libc.so`、`libm.so`、`libdl.so`、`liblog.so` 和 `libandroid.so` 由设备提供，不需要部署。

## 相关构建配置

主要文件：

```text
jni/Android.mk
jni/prebuilt/Android.mk
jni/llmserver/Android.mk
jni/prebuilt/src/Android.mk
jni/prebuilt/src/tokenizer/Android_SharedLib.mk
```

`jni/prebuilt/Android.mk` 除主 runtime 和 tokenizer 外，还声明了以下运行依赖，确保最终 `libs/arm64-v8a` 中保留完整依赖集：

```text
libsentencepiece.so
libhf-tokenizer.so
libre2.so
```

`libmtk_llm.so` 的 backend 切换逻辑位于：

```text
build_libllm.sh
jni/prebuilt/src/llm_runtime/macros.h
jni/prebuilt/src/executor/executor_factory.h
jni/prebuilt/src/executor/shared_weights.cpp
jni/prebuilt/src/executor/allocator.cpp
```

## 常见问题

### 构建时出现 `fcntl(): Bad file descriptor`

这是 NDK 主机包装器打印的告警。只要命令最终返回码为 0，并且产物已经生成，可以忽略。

### 提示没有 adb 设备

执行：

```sh
adb devices
adb get-state
```

确认设备状态为 `device`。如果显示 `unauthorized`，需要在设备上确认 USB 调试授权。

### 最终目录不是 9 个 `.so`

确认 `jni/prebuilt/Android.mk` 已声明 `libsentencepiece.so`、`libhf-tokenizer.so` 和 `libre2.so`。缺少这些声明时，默认 `ndk-build` 可能只保留 6 个库。

优先执行完整脚本重新构建，不要只执行 `ndk-build -j8`。

### 切换 USDK 和标准模式后行为不对

不要只重新链接。先清理中间对象再编译。`build_and_push_magnus.sh` 已自动执行该步骤。

### 远端哈希不一致

重新执行脚本。如果仍不一致，检查磁盘空间、adb 连接稳定性以及目标目录写入权限。

### `sha256sum: not found`

设备端需要提供 `sha256sum`。如果目标系统没有该命令，可将脚本最后的哈希验证改成文件大小比较，或从主机侧使用其他方式确认。

## 与现有构建脚本的关系

- `build_all.sh`：完整构建，但其中包含推送到 `/data/local/tmp/llm_sdk` 的逻辑。
- `build_all_usdk.sh`：完整构建 USDK backend，同样包含固定路径的 adb 推送。
- `build_runner.sh`：只构建 runner 并推送一组固定文件。
- `build_and_push_magnus.sh`：面向 Magnus libs 目录的完整构建、推送和校验脚本，支持标准/USDK 模式和自定义目标目录。

日常修改 `llmserver` 服务代码时，可以单独执行 `ndk-build -j8`。只有修改 `libcommon`、`libtokenizer` 或 `libmtk_llm` 源码时，才需要执行完整重建脚本。

## 多 KV 槽位与前缀复用

`llmserver` 现在默认初始化 2 个独立 runtime，每个 runtime 保存一套 KV、token index 和生成批次状态。这样不同 prompt 模板的 KV 不会互相覆盖，`提示词1+query` 与 `提示词2+query` 可以交替命中。

可通过启动参数调整槽位数量：

```text
--kv-cache-slots 2
```

Magnus 启动 JSON 中对应字段为 `kv_cache_slots`。槽位范围限制为 1 到 8；配置多个槽位时如果模型配置包含 `sharedWeightsPaths`，服务会自动预加载并复用共享权重，减少额外内存。

### 推荐请求方式：固定模板键

为每个提示词模板传一个固定值，不要随 query 变化：

```json
{
  "prompt": "提示词1+query",
  "cache_key": "template_1",
  "max_tokens": 256
}
```

`cache_key` 也可以写成 `template_id`。第二次请求传 `"cache_key": "template_2"`，之后的新 query 继续分别使用这两个键，就会固定命中对应的 runtime。模板键只用于定位槽位，槽位内容仍是“模板+query”；query 变化后，服务会复用 token 公共前缀并增量 prefill。每次请求结束后，槽位会记录本轮完整 prompt 去掉最后一个 token 的前缀，因此新 query 会从模板结束后的公共前缀继续，而相同 prompt 也会复用几乎全部 KV，同时保留一次正常 prefill。

### 自动模式

不传 `cache_key` / `template_id` 时，服务会在前两个请求分别预热两个槽位，后续根据 token 公共前缀长度选择最合适的槽位。两个模板如果共享很长的通用指令，自动模式可能把请求归到错误槽位；业务侧能给两个模板稳定传键时优先使用显式键。

### 清理与观察

- `"reset": true` 会重建当前选中的槽位，不清理其他槽位。
- 切换 `session_id` 会清理全部槽位，并重新预热。
- 每次请求仍默认 `keep_kv_cache=true`，显式传 `false` 会清掉该次使用的槽位。
- 响应新增字段：`mtk_cache_hit`、`mtk_cache_lane`、`mtk_reused_tokens`；日志会打印 `lane`、`reused_tokens` 和 `digest_tokens`。

## 如何编译 libllmserver.so

以下命令均需在项目根目录执行：

```sh
cd /Users/hanyu/Documents/sbc/端侧/mtk_server/mtk_server
```

### 环境检查

确认 `ndk-build` 可用：

```sh
ndk-build --version
```

当前工程使用：

- ABI：`arm64-v8a`
- STL：`c++_shared`
- Android API level：`31`
- C++ 标准：`C++17`

### 只修改 llmserver 代码时

如果只修改了 `jni/llmserver/` 下的源码，执行增量编译即可：

```sh
ndk-build -j8
```

编译结果：

```text
libs/arm64-v8a/libllmserver.so        # 设备部署用的 stripped 库
obj/local/arm64-v8a/libllmserver.so   # 带 debug_info 的调试库
```

同时会生成同目录下的 `main_server` 可执行文件。

### 强制重新编译 libllmserver.so

需要彻底重新编译时执行：

```sh
ndk-build -B -j8
```

该命令会重新编译所有 NDK 目标；若只希望确认 `llmserver` 模块的编译输入发生变化，也可以先执行常规 `ndk-build -j8`，再检查产物时间：

```sh
ls -lh libs/arm64-v8a/libllmserver.so
```

### 校验产物

确认架构和导出符号：

```sh
file libs/arm64-v8a/libllmserver.so
```

确认公共入口存在：

```sh
nm -D libs/arm64-v8a/libllmserver.so | grep llmserver_
```

计算设备部署用库的哈希：

```sh
shasum -a 256 libs/arm64-v8a/libllmserver.so
```

### 完整重建依赖库

如果修改了 `libcommon`、`libtokenizer`、`libmtk_llm` 或 backend，需要重建完整依赖。注意 `build_and_push_magnus.sh` 会同时通过 adb 推送并覆盖设备上的 9 个库：

```sh
./build_and_push_magnus.sh
```

USDK backend：

```sh
./build_and_push_magnus.sh --usdk
```

### 部署到设备

仅更新 `libllmserver.so` 时，可手动推送：

```sh
TARGET=/data/local/tmp/magnus_mandarin_multimodal_max_basic_android_aarch64_v0.3.29.1/libs

adb push libs/arm64-v8a/libllmserver.so \
  "$TARGET/libllmserver.so"

adb shell "chmod 755 $TARGET/libllmserver.so"
```

设备上的 `libmtk_llm.so` 必须与 `libllmserver.so` 使用同一套 backend 和接口版本。若更新过 `libmtk_llm.so` 或切换过标准/USDK backend，请使用完整构建脚本或重新推送对应的完整运行库。

### 启动设备端服务

从设备上的 Magnus 根目录启动：

```sh
adb shell 'cd /data/local/tmp/magnus_mandarin_multimodal_max_basic_android_aarch64_v0.3.29.1 && ./test_magnus.sh'
```

正常日志应包含：

```text
llmserver initialized model qwen3-1.7b-mt8391, vocab size: 151669, kv_cache_slots=2
llmserver HTTP listening on 0.0.0.0:12081
```
