// What Box3D takes from a C library that a browser page does not have. The app
// steps on one thread and writes no files. `src/box3d.rs` holds the allocator.
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <stdarg.h>
#include <stdio.h>
#include <time.h>

int pthread_mutex_init(pthread_mutex_t *m, const pthread_mutexattr_t *a) { return 0; }
int pthread_mutex_destroy(pthread_mutex_t *m) { return 0; }
int pthread_mutex_lock(pthread_mutex_t *m) { return 0; }
int pthread_mutex_unlock(pthread_mutex_t *m) { return 0; }
int pthread_setname_np(pthread_t t, const char *name) { return 0; }
// Only worlds with several workers use these.
int pthread_create(pthread_t *t, const pthread_attr_t *a, void *(*f)(void *), void *x) { __builtin_trap(); }
int pthread_join(pthread_t t, void **result) { __builtin_trap(); }
int sem_init(sem_t *s, int shared, unsigned value) { return 0; }
int sem_destroy(sem_t *s) { return 0; }
int sem_wait(sem_t *s) { __builtin_trap(); }
int sem_post(sem_t *s) { return 0; }
int sched_yield(void) { return 0; }
int nanosleep(const struct timespec *t, struct timespec *left) { return 0; }

// Only its profile and its log of slow steps read the clock.
int clock_gettime(clockid_t clock, struct timespec *now) {
    now->tv_sec = 0;
    now->tv_nsec = 0;
    return 0;
}

// Names and log lines come out empty.
int vsnprintf(char *restrict out, size_t size, const char *restrict format, va_list args) {
    if (size > 0) out[0] = 0;
    return 0;
}
int snprintf(char *restrict out, size_t size, const char *restrict format, ...) {
    if (size > 0) out[0] = 0;
    return 0;
}
int iprintf(const char *format, ...) { return 0; }
int fiprintf(FILE *file, const char *format, ...) { return 0; }
int __small_fprintf(FILE *file, const char *format, ...) { return 0; }
int puts(const char *text) { return 0; }

// Dumps and recordings fail to open.
FILE *fopen(const char *restrict path, const char *restrict mode) { return NULL; }
int fclose(FILE *file) { return EOF; }
size_t fread(void *restrict to, size_t size, size_t count, FILE *restrict file) { return 0; }
size_t fwrite(const void *restrict from, size_t size, size_t count, FILE *restrict file) { return 0; }
int fscanf(FILE *restrict file, const char *restrict format, ...) { return EOF; }
int fseek(FILE *file, long offset, int from) { return -1; }
long ftell(FILE *file) { return -1; }
