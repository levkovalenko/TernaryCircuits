#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <cstring>
#include <random>
#include <cstdio>
#include <vector>
#include <cassert>
#define TC17_KERNEL_TEST
#include "tc17.hpp"
using namespace tc17;
#include <iostream>
#include <fstream>
#include <set>
#include <sched.h>
#include <unistd.h>
#include <sys/resource.h>
static double busy(){
    std::ifstream f("/proc/stat");
    std::string name,rest;
    while(f>>name && name!="cpu"+std::to_string(sched_getcpu())) std::getline(f,rest);
    long long u,n,s;
    f>>u>>n>>s;
    assert(f);
    return double(u+n+s)/sysconf(_SC_CLK_TCK);
}
static double wall(){
    timespec t;
    assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);
    return t.tv_sec+1e-9*t.tv_nsec;
}
static long faults(){
    rusage r;
    assert(getrusage(RUSAGE_THREAD,&r)==0);
    return r.ru_majflt;
}
