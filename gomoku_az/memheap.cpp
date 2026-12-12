// memheap.cpp - a diagnostic LD_PRELOAD library: what is the self-play engine's memory made of?
//
// TCMalloc can sample the allocations (one in every $TCMALLOC_SAMPLE_PARAMETER bytes) and keep the
// call stack of every sampled block that is still alive.  This library writes those samples to a file
// every few minutes.  Two files taken some time apart show which call stacks keep their memory
// (a leak, or a cache that fills up) and which give it back; memheap.py reads them.
//
//   TCMALLOC_SAMPLE_PARAMETER=131072  bytes between samples; must be in the environment when the
//                                     engine starts (TCMalloc reads it once)
//   MEMHEAP_PREFIX=/dir/name          files are /dir/name.<seconds since start>.heap; nothing is
//                                     written when this is not set
//   MEMHEAP_PERIOD=120                seconds between files (default 120)
//
// Build (see memlog.c for the paths; the command is on one line):
//   g++ -O2 -Wall -Wextra -shared -fPIC -o memheap.so memheap.cpp -I$GPERF/include -L$LIB -ltcmalloc_minimal -lpthread -Wl,-rpath,$LIB
#include <gperftools/malloc_extension.h>

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>

namespace {

void writeLoop(std::string prefix, int periodSeconds) {
  const auto start = std::chrono::steady_clock::now();
  for(;;) {
    std::this_thread::sleep_for(std::chrono::seconds(periodSeconds));
    std::string sample;
    MallocExtension::instance()->GetHeapSample(&sample);
    const long elapsed = (long)std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now() - start).count();
    std::ofstream out(prefix + "." + std::to_string(elapsed) + ".heap");
    out << sample;
  }
}

struct Starter {
  Starter() {
    const char* prefix = std::getenv("MEMHEAP_PREFIX");
    if(prefix == nullptr || *prefix == 0)
      return;
    const char* period = std::getenv("MEMHEAP_PERIOD");
    const int seconds = period != nullptr ? std::atoi(period) : 120;
    std::thread(writeLoop, std::string(prefix), seconds > 0 ? seconds : 120).detach();
  }
} starter;

}  // namespace
