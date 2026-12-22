// Diagnostics use the same input and competing workers as the throughput sweep.
static atomic_ulong calls, wall_ns, cpu_ns, gap_ns;
static atomic_bool timing;
static int pause_us;

static void *predict(void *arg) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0);
    uint64_t last = 0;
    while (atomic_load(&running)) {
        if (pause_us) usleep(pause_us);
        uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        uint64_t c = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        @autoreleasepool { ane(); }
        c = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - c;
        uint64_t end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (last && atomic_load(&timing)) {
            atomic_fetch_add(&calls,1);
            atomic_fetch_add(&wall_ns,end-start);
            atomic_fetch_add(&cpu_ns,c);
            atomic_fetch_add(&gap_ns,start-last);
        }
        last=end;
    }
    return NULL;
}

typedef struct { int mask, callers, delay; } Test;
static void diagnose_case(int round, Test test) {
    const int workers[] = {4,2,1};
    pthread_t threads[12];
    int count=0;
    pause_us=test.delay;
    atomic_store(&running,true);
    for (int i=0; i<3; i++)
        if (test.mask & (1<<i))
            for (int j=0; j<workers[i]; j++)
                CHECK(!pthread_create(&threads[count++],NULL,worker,(void *)(intptr_t)i), @"worker");
    for (int j=0; j<test.callers; j++)
        CHECK(!pthread_create(&threads[count++],NULL,predict,NULL), @"predict");
    usleep(500000);
    sample(&energy);
    sample(&memory);
    unsigned long base[3];
    for (int i=0; i<3; i++) base[i]=atomic_load(&done[i]);
    calls=wall_ns=cpu_ns=gap_ns=0;
    double start=now();
    atomic_store(&timing,true);
    usleep(1500000);
    atomic_store(&timing,false);
    double duration=now()-start;
    unsigned long products[3];
    for (int i=0; i<3; i++) products[i]=atomic_load(&done[i])-base[i];
    NSDictionary *e=sample(&energy), *m=sample(&memory);
    atomic_store(&running,false);
    for (int i=0; i<count; i++) pthread_join(threads[i],NULL);
    CHECK(calls && [e[@"ANE0"] doubleValue]>0 && m[@"ANE0 RD"] && m[@"ANE0 WR"], @"Check ANE counters");
    printf("%d,%d,%d,%d,%.7f,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%.6f,%.6f,%.6f,%.0f,%.0f,%ld\n",
           round,test.mask,test.callers,test.delay,duration,products[0],products[1],products[2],
           atomic_load(&calls),atomic_load(&wall_ns),atomic_load(&cpu_ns),atomic_load(&gap_ns),
           [e[@"ANE0"] doubleValue],[e[@"CPU Energy"] doubleValue],[e[@"GPU Energy"] doubleValue],
           [m[@"ANE0 RD"] doubleValue]+[m[@"ANE0 WR"] doubleValue],
           [m[@"DCS RD"] doubleValue]+[m[@"DCS WR"] doubleValue],
           (long)NSProcessInfo.processInfo.thermalState);
    fflush(stdout);
}

static void diagnose(bool depth) {
    energy=meter(CFSTR("Energy Model"));
    memory=meter(CFSTR("AMC Stats"));
    puts("round,mask,callers,pause_us,seconds,cpu,amx,gpu,ane,wall_ns,thread_ns,gap_ns,ane_j,cpu_j,gpu_j,ane_B,dcs_B,thermal");
    if (depth) {
        int masks[]={8,9,15,12};
        for (int r=0; r<3; r++)
            for (int i=0; i<4; i++) @autoreleasepool {
                diagnose_case(r,(Test){masks[(i+r)%4],1,0});
            }
        return;
    }
    Test cases[]={{8,1,0},{15,1,0},{8,1,100},{15,2,0},{9,1,0},{8,2,0},
                  {12,1,0},{10,1,0},{14,1,0},{8,1,500},{14,2,0},{15,4,0}};
    int n=sizeof(cases)/sizeof(*cases);
    for (int r=0; r<3; r++)
        for (int i=0; i<n; i++) @autoreleasepool {
            diagnose_case(r,cases[(i*(r==0 ? 1 : r==1 ? 5 : 11)+r*5)%n]);
        }
}
