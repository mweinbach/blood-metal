// Integration test for the local conversion worker. Creates an isolated
// library inside the specified temporary root. No UI input or network.
#import "../src/panels.m"
#include <assert.h>
#include <stdlib.h>
#include <unistd.h>

static NSDictionary *parse(const uint8_t *src, size_t n) {
    assert(n>0 && n<=8192);
    NSData *payload=[NSData dataWithBytes:src length:n];
    NSDictionary *d=[NSJSONSerialization JSONObjectWithData:payload options:0 error:NULL];
    assert([d isKindOfClass:NSDictionary.class] && d[@"stage"] && d[@"detail"]);
    return d;
}

static void run_job(NSURL *root, NSURL *source, NSString *label, NSString *finalStage) {
    @autoreleasepool {
        uint8_t msg[8192];
        size_t n=bi_launch_conversion(root,source,nil,@"dflash-qat",msg,sizeof(msg));
        NSDictionary *started=parse(msg,n);
        assert([started[@"stage"] isEqual:@"started"] && [started[@"model"] isEqual:label]);
        n=bi_launch_conversion(root,source,nil,@"dflash-qat",msg,sizeof(msg));
        assert([parse(msg,n)[@"stage"] isEqual:@"error"]);
        unsigned limit=1200;
        while (biConversion && limit--) {
            usleep(50000);
            @autoreleasepool {
                size_t len=bi_poll_conversion(msg,sizeof(msg));
                if (!len) continue;
                NSDictionary *d=parse(msg,len);
                assert([d[@"model"] isEqual:label]);
                fprintf(stderr,"%s · %s · %.0f%%\n",label.UTF8String,[d[@"stage"] UTF8String],[d[@"percent"] doubleValue]);
                if ([finalStage isEqual:@"cancelled"] && !biStopping) bi_stop_conversion();
                if (!biConversion) {
                    if (![d[@"stage"] isEqual:finalStage]) fprintf(stderr,"%s\n",[d[@"detail"] UTF8String]);
                    assert([d[@"stage"] isEqual:finalStage]);
                    if ([finalStage isEqual:@"ready"]) assert([d[@"percent"] doubleValue]==100);
                }
            }
        }
        assert(!biConversion && !biStopping && biOffset==0 && !biEvents);
        assert(!bi_poll_conversion(msg,sizeof(msg)));
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        assert(argc==3);
        NSURL *root=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]] isDirectory:YES];
        assert([bi_fit_arguments(@"metal-13.50-2") isEqual:(@[@"--budget-gb",@"13.50",@"--metal-error-pct",@"2"])]);
        assert([bi_fit_arguments(@"metal-13.50-2-prefill") isEqual:(@[@"--budget-gb",@"13.50",@"--metal-error-pct",@"2",@"--metal-workload",@"prefill"])]);
        assert([[bi_fit_arguments(@"metal-13.50-10-mixed") lastObject] isEqual:@"mixed"]);
        assert(!bi_fit_arguments(@"metal-13.50-2-invalid") && !bi_fit_arguments(@"metal-13.50-2-mixed-extra"));
        assert([bi_fit_arguments(@"budget-13.50") isEqual:(@[@"--budget-gb",@"13.50"])]);
        assert([bi_fit_arguments(@"metal-13.50-10") lastObject] && !bi_fit_arguments(@"metal-13.50-110"));
        assert([bi_fit_arguments(@"dflash-qat") isEqual:(@[@"--profile",@"dflash-qat"])]);

        NSURL *input=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]] isDirectory:YES];
        NSURL *packs=[root URLByAppendingPathComponent:@".blood-inference/models"];
        NSURL *target=[packs URLByAppendingPathComponent:@"m5-dflash-qat-2"];
        NSFileManager *fm=NSFileManager.defaultManager;
        assert(![fm fileExistsAtPath:target.path]);
        run_job(root,root,@"m5-dflash-qat-2",@"error");
        run_job(root,input,@"m5-dflash-qat-2",@"cancelled");
        assert(![fm fileExistsAtPath:target.path]);
        run_job(root,input,@"m5-dflash-qat-2",@"ready");
        assert([fm fileExistsAtPath:[target URLByAppendingPathComponent:@"blood.json"].path]);
        assert([fm fileExistsAtPath:[target URLByAppendingPathComponent:@"model.safetensors"].path]);
        for (NSString *name in [fm contentsOfDirectoryAtPath:packs.path error:NULL]) {
            assert(![name hasPrefix:@"."]);
        }
        puts("Conversion worker passed error, cancellation, event delivery, non-overwrite and pack publication checks.");
    }
    return 0;
}
