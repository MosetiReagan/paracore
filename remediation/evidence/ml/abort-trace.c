/* Diagnostic only: retain a native backtrace while preserving SIGABRT failure. */
#include <execinfo.h>
#include <signal.h>
#include <stdlib.h>
#include <unistd.h>

__attribute__((noreturn)) void abort(void) {
    void *frames[128];
    const char prefix[] = "LOCAL_AI_DIAGNOSTIC_ABORT_BACKTRACE\n";
    write(STDERR_FILENO, prefix, sizeof(prefix) - 1);
    backtrace_symbols_fd(frames, backtrace(frames, 128), STDERR_FILENO);
    signal(SIGABRT, SIG_DFL);
    raise(SIGABRT);
    _exit(134);
}
