#include <pthread.h>
#include <time.h>

static atomic_bool running;
static atomic_ulong done[4];
static Meter energy, memory;

static double now(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9;
}

static void *worker(void *arg) {
    int id = (int)(intptr_t)arg;
    // Count completed matrix products, including every spatial block in the ANE batch.
    int products = id==2 ? 8 : id==3 ? width/N : 1;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0);
    float *out = id<2 ? malloc(sizeof(a)) : NULL;
    while (atomic_load(&running)) {
        switch(id) {
            case 0: neon(out); break;
            case 1: amx(out); break;
            case 2: @autoreleasepool { gpu(); } break;
            case 3: @autoreleasepool { ane(); } break;
        }
        atomic_fetch_add(&done[id], products);
    }
    if (out) {
        for (int i=0; i<NN; i++) CHECK(out[i]==ref[i], @"Concurrent worker %d failed",id);
        free(out);
    }
    return NULL;
}

static void trial(int round, int mask, int windows) {
    const int workers[] = {4,2,1,1};
    pthread_t threads[8];
    int count = 0;
    atomic_store(&running,true);
    for (int id=0; id<4; id++)
        if (mask & (1<<id))
            for (int j=0; j<workers[id]; j++)
                CHECK(!pthread_create(&threads[count++],NULL,worker,(void *)(intptr_t)id), @"pthread_create");
    usleep(400000);
    sample(&energy);
    sample(&memory);
    unsigned long last[4];
    for (int i=0; i<4; i++) last[i]=atomic_load(&done[i]);
    double start=now();
    for (int w=0; w<windows; w++) @autoreleasepool {
        usleep(250000);
        NSDictionary *e=sample(&energy), *m=sample(&memory);
        CHECK(e[@"CPU Energy"] && e[@"GPU Energy"] && e[@"ANE0"] && m[@"DCS RD"] && m[@"DCS WR"],
              @"Required counters missing %@ %@",e.allKeys,m.allKeys);
        double end=now();
        printf("%d,%d,%d,%.7f",round,mask,w,end-start);
        start=end;
        for (int i=0; i<4; i++) {
            unsigned long n=atomic_load(&done[i]);
            printf(",%lu",n-last[i]);
            last[i]=n;
        }
        printf(",%.7f,%.7f,%.7f,%.0f,%.0f,%ld\n",[e[@"CPU Energy"] doubleValue],
               [e[@"GPU Energy"] doubleValue],[e[@"ANE0"] doubleValue],
               [m[@"DCS RD"] doubleValue],[m[@"DCS WR"] doubleValue],
               (long)NSProcessInfo.processInfo.thermalState);
        fflush(stdout);
    }
    atomic_store(&running,false);
    for (int i=0; i<count; i++) pthread_join(threads[i],NULL);
    NSLog(@"round %d mask %d complete",round,mask);
}

static void trials(BOOL quick) {
    energy=meter(CFSTR("Energy Model"));
    memory=meter(CFSTR("AMC Stats"));
    puts("round,mask,window,seconds,cpu,amx,gpu,ane,cpu_j,gpu_j,ane_j,read_B,write_B,thermal");
    if (quick) {
        for (int mask=0; mask<=8; mask=mask?mask*2:1) trial(0,mask,4);
        trial(0,15,4);
        return;
    }
    // Rotate the sequence between rounds to spread temperature and scheduling effects.
    int order[]={1,14,5,10,3,12,15,0,6,9,2,13,4,11,8,7};
    for (int r=0; r<3; r++)
        for (int i=0; i<16; i++)
            trial(r,order[(i*(2*r+1)+5*r)%16],8);
}
