#ifndef LLMSERVER_LLMSERVER_H_
#define LLMSERVER_LLMSERVER_H_

#ifdef __cplusplus
extern "C" {
#endif

void llmserver_start(const char* json_params);
void llmserver_stop();

#ifdef __cplusplus
}
#endif

#endif // LLMSERVER_LLMSERVER_H_
