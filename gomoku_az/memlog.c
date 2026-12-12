/* Memory logger for the self-play engine. The engine is built with TCMalloc; this library is loaded
   into it with LD_PRELOAD (run.py does that when $SELFPLAY_PRELOAD names the built library) and
   needs no change to the engine.

     MEMLOG_FILE     where to write; without it the library does nothing
     MEMLOG_PERIOD   seconds between lines, default 30
     MEMLOG_RELEASE  if above 0, every that many seconds hand the memory TCMalloc keeps free back to the system

   One line per period (sizes in GB): rss, rss_anon, rss_file (what the system counts), threads, then from
   TCMalloc in_use (held by the program), heap (taken from the system), page_free (free, but still held by
   TCMalloc and so in rss), unmapped (given back), central, transfer, thread_cache (more free lists).
   Every 10 minutes TCMalloc's own report is added to MEMLOG_FILE.stats.

   Build:  gcc -O2 -shared -fPIC -o memlog.so memlog.c -I<gperftools include> -L<its lib> -ltcmalloc_minimal -lpthread */
#define _GNU_SOURCE
#include <gperftools/malloc_extension_c.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#define GB 1073741824.0

static double number(const char *name, double fallback) {
    const char *v = getenv(name);
    return v && *v ? atof(v) : fallback;
}

static double property(const char *name) {
    size_t v = 0;
    return MallocExtension_GetNumericProperty(name, &v) ? v / GB : -1;
}

static void process_status(double *rss, double *anon, double *file, long *threads) {
    *rss = *anon = *file = -1;
    *threads = -1;
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    long v;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "VmRSS: %ld", &v) == 1) *rss = v / 1048576.0;
        else if (sscanf(line, "RssAnon: %ld", &v) == 1) *anon = v / 1048576.0;
        else if (sscanf(line, "RssFile: %ld", &v) == 1) *file = v / 1048576.0;
        else if (sscanf(line, "Threads: %ld", &v) == 1) *threads = v;
    }
    fclose(f);
}

static void *logger(void *unused) {
    (void)unused;
    const char *path = getenv("MEMLOG_FILE");
    unsigned period = (unsigned)number("MEMLOG_PERIOD", 30);
    double release = number("MEMLOG_RELEASE", 0);
    char stats_path[4096];
    snprintf(stats_path, sizeof stats_path, "%s.stats", path);
    static char report[65536];
    time_t start = time(NULL), last_stats = 0, last_release = start;
    for (;;) {
        time_t now = time(NULL);
        if (release > 0 && now - last_release >= release) {
            MallocExtension_ReleaseFreeMemory();
            last_release = now;
        }
        FILE *f = fopen(path, "a");
        if (f) {
            if (ftell(f) == 0)
                fputs("elapsed_s,rss,rss_anon,rss_file,threads,in_use,heap,page_free,unmapped,central,transfer,thread_cache\n", f);
            double rss, anon, file;
            long threads;
            process_status(&rss, &anon, &file, &threads);
            fprintf(f, "%ld,%.3f,%.3f,%.3f,%ld,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", (long)(now - start), rss, anon, file,
                    threads, property("generic.current_allocated_bytes"), property("generic.heap_size"),
                    property("tcmalloc.pageheap_free_bytes"), property("tcmalloc.pageheap_unmapped_bytes"),
                    property("tcmalloc.central_cache_free_bytes"), property("tcmalloc.transfer_cache_free_bytes"),
                    property("tcmalloc.current_total_thread_cache_bytes"));
            fclose(f);
        }
        if (now - last_stats >= 600) {
            last_stats = now;
            MallocExtension_GetStats(report, sizeof report);
            FILE *s = fopen(stats_path, "a");
            if (s) {
                fprintf(s, "===== %ld s after start\n%s\n", (long)(now - start), report);
                fclose(s);
            }
        }
        sleep(period ? period : 30);
    }
    return NULL;
}

__attribute__((constructor)) static void start_logger(void) {
    if (!getenv("MEMLOG_FILE")) return;
    pthread_t t;
    if (pthread_create(&t, NULL, logger, NULL) == 0) pthread_detach(t);
}
