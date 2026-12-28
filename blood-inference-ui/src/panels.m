// Keep AppKit panels on the main thread. Blood owns all state and inference.
#import <AppKit/AppKit.h>
#include <stdint.h>
#include <string.h>

static NSString *bi_text(const uint8_t *bytes, size_t count) {
    return [[[NSString alloc] initWithBytes:bytes length:count
                                   encoding:NSUTF8StringEncoding] autorelease];
}

static size_t bi_path(NSURL *url, uint8_t *out, size_t cap) {
    if (!url.isFileURL) return 0;
    NSData *data = [url.path dataUsingEncoding:NSUTF8StringEncoding];
    if (data.length == 0 || data.length > cap) return 0;
    memcpy(out, data.bytes, data.length);
    return data.length;
}

size_t bi_choose_folder(uint8_t *out, size_t cap) {
    @autoreleasepool {
        NSOpenPanel *panel = [NSOpenPanel openPanel];
        panel.canChooseFiles = NO;
        panel.canChooseDirectories = YES;
        panel.allowsMultipleSelection = NO;
        panel.prompt = @"Choose model";
        if ([panel runModal] != NSModalResponseOK) return 0;
        return bi_path(panel.URL, out, cap);
    }
}

size_t bi_save_path(const uint8_t *suggested, size_t length, uint8_t *out, size_t cap) {
    @autoreleasepool {
        NSSavePanel *panel = [NSSavePanel savePanel];
        panel.nameFieldStringValue = bi_text(suggested, length);
        if ([panel runModal] != NSModalResponseOK) return 0;
        return bi_path(panel.URL, out, cap);
    }
}

size_t bi_resources(uint8_t *out, size_t cap) {
    @autoreleasepool {
        NSURL *url = NSBundle.mainBundle.resourceURL;
        if (![[NSBundle.mainBundle.bundleURL pathExtension] isEqualToString:@"app"]) return 0;
        return bi_path(url, out, cap);
    }
}

int32_t bi_copy_text(const uint8_t *text, size_t length) {
    @autoreleasepool {
        NSString *value = bi_text(text, length);
        if (value == nil) return 0;
        NSPasteboard *board = NSPasteboard.generalPasteboard;
        [board clearContents];
        return [board setString:value forType:NSPasteboardTypeString] ? 1 : 0;
    }
}

// The Blood ui.View.field control is single-line on macOS. Use a temporary
// plain-text responder for code and multiline prompts. The single owner of the
// committed prompt remains Lab. Cancellation leaves that value untouched.
size_t bi_edit_prompt(const uint8_t *text, size_t length, uint8_t *out, size_t cap) {
    @autoreleasepool {
        if (![NSThread isMainThread] || out == NULL) return 0;
        NSString *initial = bi_text(text, length);
        if (initial == nil) return 0;
        NSAlert *panel = [[[NSAlert alloc] init] autorelease];
        panel.messageText = @"Edit prompt";
        [panel addButtonWithTitle:@"Use prompt"];
        [panel addButtonWithTitle:@"Cancel"];
        NSScrollView *scroll = [[[NSScrollView alloc] initWithFrame:NSMakeRect(0,0,600,300)] autorelease];
        scroll.hasVerticalScroller = YES;
        scroll.borderType = NSBezelBorder;
        NSSize frame = scroll.contentSize;
        NSTextView *editor = [[[NSTextView alloc] initWithFrame:NSMakeRect(0,0,frame.width,frame.height)] autorelease];
        editor.richText = NO;
        editor.importsGraphics = NO;
        editor.allowsUndo = YES;
        editor.automaticQuoteSubstitutionEnabled = NO;
        editor.automaticDashSubstitutionEnabled = NO;
        editor.automaticTextReplacementEnabled = NO;
        editor.automaticSpellingCorrectionEnabled = NO;
        editor.smartInsertDeleteEnabled = NO;
        editor.continuousSpellCheckingEnabled = NO;
        editor.grammarCheckingEnabled = NO;
        editor.textContainerInset = NSMakeSize(8,8);
        editor.horizontallyResizable = NO;
        editor.verticallyResizable = YES;
        editor.autoresizingMask = NSViewWidthSizable;
        editor.minSize = frame;
        editor.maxSize = NSMakeSize(CGFLOAT_MAX,CGFLOAT_MAX);
        editor.textContainer.widthTracksTextView = YES;
        editor.textContainer.containerSize = NSMakeSize(frame.width,CGFLOAT_MAX);
        editor.font = [NSFont monospacedSystemFontOfSize:13.0 weight:NSFontWeightRegular];
        editor.accessibilityLabel = @"Multiline prompt";
        editor.string = initial;
        editor.selectedRange = NSMakeRange(initial.length,0);
        [editor scrollRangeToVisible:editor.selectedRange];
        scroll.documentView = editor;
        panel.accessoryView = scroll;
        panel.window.initialFirstResponder = editor;
        [panel.window makeFirstResponder:editor];
        if ([panel runModal] != NSAlertFirstButtonReturn) return 0;
        NSData *data = [editor.string dataUsingEncoding:NSUTF8StringEncoding];
        if (!data || data.length > cap) return cap + 2;
        if (data.length) memcpy(out, data.bytes, data.length);
        return data.length + 1;
    }
}

// Window-scoped UI verification can use this number without inspecting other apps.
uint64_t bi_main_window(void) {
    @autoreleasepool {
        for (NSWindow *window in NSApp.windows) {
            if (window.visible && [window.title isEqualToString:@"Blood Inference"]) {
                return (uint64_t)window.windowNumber;
            }
        }
        return 0;
    }
}


// Conversion is an optional, offline subprocess. Decode never loads Python
// into the UI process. The runner uses a fixed tool, environment and argv.
static NSTask *biConversion;
static NSURL *biEvents;
static NSString *biOutput;
static NSUInteger biOffset;
static BOOL biStopping;

static size_t bi_conversion_json(NSString *stage, NSString *detail, double value,
                                 NSString *model, uint8_t *out, size_t cap) {
    NSDictionary *doc = @{@"stage":stage, @"detail":detail ?: @"", @"percent":@(value),
                          @"model":model ?: @""};
    NSData *json = [NSJSONSerialization dataWithJSONObject:doc options:0 error:NULL];
    if (!out || json.length > cap) return 0;
    memcpy(out, json.bytes, json.length);
    return json.length;
}

static void bi_conversion_end(void) {
    [biConversion release]; biConversion = nil;
    [biOutput release]; biOutput = nil;
    [biEvents release]; biEvents = nil;
    biOffset = 0;
    biStopping = NO;
}

// Encode only structured converter options. The labels in the sheet and
// destination name are independent of the individual command arguments.
static NSArray *bi_fit_arguments(NSString *profile) {
    if ([profile hasPrefix:@"budget-"]) return @[@"--budget-gb",[profile substringFromIndex:7]];
    if ([profile hasPrefix:@"metal-"]) {
        NSArray *parts=[profile componentsSeparatedByString:@"-"];
        if ((parts.count!=3 && parts.count!=4) || ![@[@"2",@"10"] containsObject:parts[2]]) return nil;
        NSArray *args=@[@"--budget-gb",parts[1],@"--metal-error-pct",parts[2]];
        if (parts.count==3) return args;
        if (![@[@"mixed",@"prefill"] containsObject:parts[3]]) return nil;
        return [args arrayByAddingObjectsFromArray:@[@"--metal-workload",parts[3]]];
    }
    return @[@"--profile",profile];
}

// This local job runner is shared by the converter and timing sheets. An
// inactive lab job always owns a log pair. Never load Python in the renderer.
static BOOL biMeasuring;
static size_t bi_local_job(NSURL *root, NSURL *python, NSArray *args, NSString *tag, BOOL timing,
                           uint8_t *out, size_t cap) {
    if (biConversion) return bi_conversion_json(@"error",@"Another task is already running.",0,nil,out,cap);
    NSError *error=nil;
    NSFileManager *fm=NSFileManager.defaultManager;
    NSURL *logs=[root URLByAppendingPathComponent:@".work/conversions"];
    if (![fm createDirectoryAtURL:logs withIntermediateDirectories:YES attributes:nil error:&error])
        return bi_conversion_json(@"error",error.localizedDescription,0,nil,out,cap);
    NSString *nonce=NSUUID.UUID.UUIDString;
    NSURL *ev=[logs URLByAppendingPathComponent:[nonce stringByAppendingString:@".jsonl"]];
    NSURL *err=[logs URLByAppendingPathComponent:[nonce stringByAppendingString:@".log"]];
    for (NSURL *url in @[ev,err]) {
        if (![fm createFileAtPath:url.path contents:nil attributes:@{NSFilePosixPermissions:@0600}])
            return bi_conversion_json(@"error",@"Unable to create the local progress log.",0,nil,out,cap);
    }
    NSTask *worker=[[[NSTask alloc] init] autorelease];
    worker.executableURL=python;
    worker.currentDirectoryURL=root;
    worker.arguments=args;
    worker.standardInput=NSFileHandle.fileHandleWithNullDevice;
    worker.standardOutput=[NSFileHandle fileHandleForWritingAtPath:ev.path];
    worker.standardError=[NSFileHandle fileHandleForWritingAtPath:err.path];
    if (!worker.standardOutput || !worker.standardError)
        return bi_conversion_json(@"error",@"Unable to open the progress log.",0,nil,out,cap);
    if (![worker launchAndReturnError:&error])
        return bi_conversion_json(@"error",error.localizedDescription,0,nil,out,cap);
    [worker.standardOutput closeFile];
    [worker.standardError closeFile];
    biConversion=[worker retain];
    biOutput=[tag copy];
    biEvents=[ev retain];
    biMeasuring=timing;
    return bi_conversion_json(timing?@"benchmark":@"started",timing?@"Preparing the timing fixtures":@"Inspecting source tensors",
                              0,biOutput,out,cap);
}

static size_t bi_launch_comparison(NSURL *root, NSString *model, NSString *baseline, NSString *draft,
                                   NSString *kernel, BOOL sustained, uint8_t *out,size_t cap) {
    @autoreleasepool {
        NSFileManager *fm=NSFileManager.defaultManager;
        NSURL *(^item)(NSString *)=^NSURL *(NSString *path){return [root URLByAppendingPathComponent:path];};
        NSURL *python=item(@".work/oracle/bin/python");
        if (![fm isExecutableFileAtPath:python.path]) python=item(@".venv/bin/python");
        NSURL *tool=item(@"blood-inference/tools/lab_compare.py");
        NSURL *engine=item(@"blood-inference/blood-inference");
        if (![fm isExecutableFileAtPath:python.path] || ![fm isExecutableFileAtPath:engine.path] ||
            ![fm isReadableFileAtPath:tool.path] || ![fm isReadableFileAtPath:kernel])
            return bi_conversion_json(@"error",@"Build the local Blood worker and set up the benchmark environment.",0,nil,out,cap);
        NSArray *args=@[@"-E",@"-s",@"-u",tool.path,
              [@"--candidate=" stringByAppendingString:model],
              [@"--reference=" stringByAppendingString:baseline],
              [@"--draft=" stringByAppendingString:draft],
              @"--exe",engine.path,@"--kernel",kernel,@"--preset",sustained?@"sustained":@"quick"];
        NSString *name=[NSString stringWithFormat:@"%@  /  %@",model,baseline];
        return bi_local_job(root,python,args,name,YES,out,cap);
    }
}

size_t bi_measure_packs(const uint8_t *project,size_t length,const uint8_t *selected,size_t m,
                        const uint8_t *assistant,size_t d,const uint8_t *library,size_t l,
                        uint8_t *out,size_t cap) {
    @autoreleasepool {
        if (biConversion) return bi_conversion_json(@"error",@"Another task is already running.",0,nil,out,cap);
        NSURL *root=[NSURL fileURLWithPath:bi_text(project,length) isDirectory:YES].URLByStandardizingPath;
        NSURL *bank=[root URLByAppendingPathComponent:@".blood-inference/models"];
        NSString *model=bi_text(selected,m).lastPathComponent;
        NSString *draft=bi_text(assistant,d).lastPathComponent;
        NSFileManager *fm=NSFileManager.defaultManager;
        NSMutableArray *names=[NSMutableArray array];
        BOOL haveTarget=NO,haveDraft=NO;
        for (NSString *name in [fm contentsOfDirectoryAtPath:bank.path error:NULL]) {
            if ([name hasPrefix:@"."])continue;
            NSURL *folder=[bank URLByAppendingPathComponent:name];
            NSURL *doc=[folder URLByAppendingPathComponent:@"blood.json"];
            NSDictionary *info=[fm attributesOfItemAtPath:doc.path error:NULL];
            if (!info || info.fileSize>1048576)continue;
            NSData *data=[NSData dataWithContentsOfURL:doc options:0 error:NULL];
            if (!data) continue;
            id record=[NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
            if (![record isKindOfClass:NSDictionary.class])continue;
            if ([record[@"network"] isEqual:@"glimmer1.5"]) {
                if ([name isEqual:model])haveTarget=YES;
                else [names addObject:name];
            } else if ([record[@"network"] isEqual:@"dflash2"] && [name isEqual:draft]) haveDraft=YES;
        }
        if (!haveTarget || !haveDraft || !names.count ||
            ![bi_text(selected,m).stringByStandardizingPath isEqual:[bank URLByAppendingPathComponent:model].path] ||
            ![bi_text(assistant,d).stringByStandardizingPath isEqual:[bank URLByAppendingPathComponent:draft].path]) {
            return bi_conversion_json(@"error",@"Choose a target and a DFlash-2 assistant in Local models. Add a second target for comparison.",0,nil,out,cap);
        }
        [names sortUsingSelector:@selector(localizedStandardCompare:)];
        NSAlert *sheet=[[[NSAlert alloc] init] autorelease];
        sheet.messageText=@"Compare local checkpoints";
        sheet.informativeText=[NSString stringWithFormat:@"Run %@ and the comparison target on the same prompts with %@. Blood checks every output ID in target, automatic and forked decoding. Only a complete, matching pair updates the chart.",model,draft];
        [sheet addButtonWithTitle:@"Run benchmark"];
        [sheet addButtonWithTitle:@"Cancel"];
        NSView *view=[[[NSView alloc] initWithFrame:NSMakeRect(0,0,390,96)] autorelease];
        NSTextField *label=[NSTextField labelWithString:@"Compare with"];
        label.frame=NSMakeRect(0,63,102,24);
        [view addSubview:label];
        NSPopUpButton *control=[[[NSPopUpButton alloc] initWithFrame:NSMakeRect(106,62,280,28) pullsDown:NO] autorelease];
        [control addItemsWithTitles:names];
        if ([names containsObject:@"target-m5"]) [control selectItemWithTitle:@"target-m5"];
        [view addSubview:control];
        NSPopUpButton *suite=[[[NSPopUpButton alloc] initWithFrame:NSMakeRect(0,28,387,28) pullsDown:NO] autorelease];
        [suite addItemsWithTitles:@[@"Quick   ·   2 prompts   ·   128 tokens   ·   12 runs",
                                    @"Sustained   ·   4 prompts   ·   384 tokens   ·   48 runs"]];
        [view addSubview:suite];
        NSTextField *hint=[NSTextField labelWithString:@"Uses the built-in prompts only. Each run starts a fresh process."];
        hint.font=[NSFont systemFontOfSize:11.0];
        hint.textColor=NSColor.secondaryLabelColor;
        hint.frame=NSMakeRect(0,2,389,20);
        [view addSubview:hint];
        sheet.accessoryView=view;
        if ([sheet runModal]!=NSAlertFirstButtonReturn) return 0;
        return bi_launch_comparison(root,model,control.titleOfSelectedItem,draft,bi_text(library,l),
                                    suite.indexOfSelectedItem==1,out,cap);
    }
}

// The panel and the integration test share the exact same progress,
// destination selection and local subprocess implementation.
static size_t bi_launch_conversion(NSURL *root, NSURL *input, NSURL *target,
                                   NSString *profile, uint8_t *out, size_t cap) {
    @autoreleasepool {
        if (biConversion) return bi_conversion_json(@"error", @"Another conversion is in progress.", 0, nil, out, cap);
        NSFileManager *fm = [NSFileManager defaultManager];
        NSURL *(^item)(NSString *) = ^NSURL *(NSString *path) { return [root URLByAppendingPathComponent:path]; };
        NSURL *python = item(@".work/oracle/bin/python");
        if (![fm isExecutableFileAtPath:python.path]) python = item(@".venv/bin/python");
        NSURL *script = item(@"blood-inference/tools/build_mac.py");
        NSURL *engine = item(@"blood-inference/blood-inference");
        NSString *base = [@"m5-" stringByAppendingString:profile];
        NSString *tag = base;
        NSURL *dest = nil;
        for (int n=1; n<=999; ++n) {
            tag = n==1 ? base : [NSString stringWithFormat:@"%@-%d",base,n];
            dest = item([@".blood-inference/models" stringByAppendingPathComponent:tag]);
            if (![fm fileExistsAtPath:dest.path]) break;
        }
        if ([fm fileExistsAtPath:dest.path])
            return bi_conversion_json(@"error",@"Choose another output name or archive an earlier pack.",0,nil,out,cap);
        NSArray *settings=bi_fit_arguments(profile);
        if (!settings) return bi_conversion_json(@"error",@"Unknown tuning setting.",0,nil,out,cap);
        NSArray *args = [@[@"-E",@"-s",@"-u",script.path,input.path,dest.path,@"--engine",engine.path]
                         arrayByAddingObjectsFromArray:settings];
        if (target) args=[args arrayByAddingObjectsFromArray:@[@"--target",target.path]];
        return bi_local_job(root,python,args,tag,NO,out,cap);
    }
}

size_t bi_begin_conversion(const uint8_t *project, size_t length, uint8_t *out, size_t cap) {
    @autoreleasepool {
        if (biConversion) return bi_conversion_json(@"error", @"Another conversion is in progress.", 0, nil, out, cap);
        NSFileManager *fm = [NSFileManager defaultManager];
        NSURL *root = [NSURL fileURLWithPath:bi_text(project, length) isDirectory:YES].URLByStandardizingPath;
        NSURL *(^item)(NSString *) = ^NSURL *(NSString *path) { return [root URLByAppendingPathComponent:path]; };
        NSURL *python = item(@".work/oracle/bin/python");
        if (![fm isExecutableFileAtPath:python.path]) python = item(@".venv/bin/python");
        NSURL *script = item(@"blood-inference/tools/build_mac.py");
        NSURL *engine = item(@"blood-inference/blood-inference");
        if (![fm isExecutableFileAtPath:python.path] || ![fm isExecutableFileAtPath:engine.path] ||
            ![fm isReadableFileAtPath:script.path]) {
            return bi_conversion_json(@"error", @"Install the conversion environment and build the Blood CLI first. See the local setup guide.", 0, nil, out, cap);
        }
        NSOpenPanel *panel = [NSOpenPanel openPanel];
        panel.canChooseFiles = NO;
        panel.canChooseDirectories = YES;
        panel.allowsMultipleSelection = NO;
        panel.title = @"Prepare Glimmer 1.5 or its assistant";
        panel.message = @"Choose a local checkpoint. Fitting an original BF16 assistant also needs the original target in the next step. Originals stay intact.";
        panel.prompt = @"Continue";
        NSArray *profiles = @[@"balanced", @"compact", @"small", @"fast", @"precise", @"budget", @"dflash", @"dflash-qat"];
        NSArray *labels = @[@"Balanced     ·   14.36 GB   ·   Q3/Q4, M5 lanes",
                            @"Compact     ·   13.96 GB   ·   Q3/Q4, M5 lanes",
                            @"Small          ·   13.50 GB   ·   Q3/Q4, M5 lanes",
                            @"Fast            ·   14.36 GB   ·   Q4, group 256",
                            @"Precise       ·   15.67 GB   ·   Q4, group 64",
                            @"Custom      ·   Choose weight budget in GB…",
                            @"DFlash-2    ·    1.75 GB   ·   fit original BF16",
                            @"DFlash-2    ·    1.75 GB   ·   preserve QAT codes"];
        NSView *view = [[[NSView alloc] initWithFrame:NSMakeRect(0,0,455,64)] autorelease];
        NSTextField *label = [NSTextField labelWithString:@"M5 profile"];
        label.frame = NSMakeRect(0,35,84,23);
        [view addSubview:label];
        NSPopUpButton *select = [[[NSPopUpButton alloc] initWithFrame:NSMakeRect(86,31,366,31) pullsDown:NO] autorelease];
        [select addItemsWithTitles:labels];
        [view addSubview:select];
        NSTextField *info = [NSTextField labelWithString:@"Allow 20 GB free disk and 64 GB unified memory for BF16 calibration."];
        info.font = [NSFont systemFontOfSize:11];
        info.textColor = NSColor.secondaryLabelColor;
        info.frame = NSMakeRect(0,4,454,20);
        [view addSubview:info];
        panel.accessoryView = view;
        panel.accessoryViewDisclosed = YES;
        if ([panel runModal] != NSModalResponseOK || !panel.URL.isFileURL) return 0;
        NSInteger idx = select.indexOfSelectedItem;
        if (idx < 0 || idx >= (NSInteger)profiles.count) return 0;
        NSString *profile = profiles[idx];
        NSURL *input = [[panel.URL copy] autorelease];
        NSURL *target = nil;
        if ([profile isEqualToString:@"budget"]) {
            NSAlert *budget = [[[NSAlert alloc] init] autorelease];
            budget.messageText = @"Choose the target weight budget";
            budget.informativeText = @"Enter 12.21 to 15.45 GB. Choose the lowest measured fitting error, or let Blood time this Mac before fitting from BF16. The percentage sets a relative tolerance on layer error. It does not predict output quality. The assistant, cache and workspace use extra memory.";
            [budget addButtonWithTitle:@"Fit from BF16"];
            [budget addButtonWithTitle:@"Cancel"];
            NSView *row = [[[NSView alloc] initWithFrame:NSMakeRect(0,0,390,95)] autorelease];
            NSTextField *field = [NSTextField textFieldWithString:@"13.96"];
            field.frame = NSMakeRect(0,64,85,24);
            field.alignment = NSTextAlignmentRight;
            NSTextField *unit = [NSTextField labelWithString:@"GB of target weights"];
            unit.frame = NSMakeRect(96,65,209,21);
            [row addSubview:field];
            [row addSubview:unit];
            NSPopUpButton *objective = [[[NSPopUpButton alloc] initWithFrame:NSMakeRect(0,30,386,29) pullsDown:NO] autorelease];
            [objective addItemsWithTitles:@[@"Lowest calibration error",
                                           @"Verification   ·   +2% calibration error limit",
                                           @"Verification   ·   +10% calibration error limit",
                                           @"Prompt prefill   ·   +2% calibration error limit",
                                           @"Prompt prefill   ·   +10% calibration error limit",
                                           @"Prefill + verification   ·   +2% error limit",
                                           @"Prefill + verification   ·   +10% error limit"]];
            [row addSubview:objective];
            NSTextField *hint=[NSTextField labelWithString:@"Metal tests use 256-row prompts and 16-row verification blocks."];
            hint.font=[NSFont systemFontOfSize:11.0];
            hint.textColor=NSColor.secondaryLabelColor;
            hint.frame=NSMakeRect(0,4,389,18);
            [row addSubview:hint];
            budget.accessoryView = row;
            budget.window.initialFirstResponder = field;
            for (;;) {
                if (budget.runModal != NSAlertFirstButtonReturn) return 0;
                NSString *value = [[field.stringValue stringByTrimmingCharactersInSet:
                                   NSCharacterSet.whitespaceAndNewlineCharacterSet]
                                   stringByReplacingOccurrencesOfString:@"," withString:@"."];
                NSScanner *scanner = [NSScanner scannerWithString:value];
                scanner.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"];
                double gb = 0;
                if ([scanner scanDouble:&gb] && scanner.isAtEnd && gb>=12.21 && gb<=15.45) {
                    // Round down to cents so the chosen folder and converter agree.
                    NSUInteger cents = (NSUInteger)floor(gb*100.0+1e-8);
                    NSString *amount=[NSString stringWithFormat:@"%lu.%02lu",
                                       (unsigned long)(cents/100),(unsigned long)(cents%100)];
                    if (objective.indexOfSelectedItem==0) {
                        profile=[@"budget-" stringByAppendingString:amount];
                    } else {
                        NSInteger choice=objective.indexOfSelectedItem;
                        NSString *scope=choice<=2 ? @"" : (choice<=4 ? @"-prefill" : @"-mixed");
                        profile=[NSString stringWithFormat:@"metal-%@-%@%@",amount,
                                 choice%2==1 ? @"2" : @"10",scope];
                    }
                    break;
                }
                budget.messageText = @"Enter an amount between 12.21 and 15.45 GB";
                NSBeep();
            }
        }
        if ([profile isEqualToString:@"dflash"]) {
            NSOpenPanel *basePanel = [NSOpenPanel openPanel];
            basePanel.canChooseFiles = NO;
            basePanel.canChooseDirectories = YES;
            basePanel.allowsMultipleSelection = NO;
            basePanel.title = @"Select the original Glimmer target";
            basePanel.message = @"Select the BF16 target folder for DFlash-2 calibration. The converter reads its hidden activations to fit the assistant.";
            basePanel.directoryURL = input.URLByDeletingLastPathComponent;
            basePanel.prompt = @"Fit assistant";
            if ([basePanel runModal] != NSModalResponseOK || !basePanel.URL.isFileURL) return 0;
            target = basePanel.URL;
        }
        return bi_launch_conversion(root, input, target, profile, out, cap);
    }
}

size_t bi_poll_conversion(uint8_t *out, size_t cap) {
    @autoreleasepool {
        if (!biConversion) return 0;
        BOOL active = biConversion.running;
        NSFileHandle *file = [NSFileHandle fileHandleForReadingAtPath:biEvents.path];
        unsigned long long size = [file seekToEndOfFile];
        if (active && size==biOffset) { [file closeFile]; return 0; }
        [file seekToFileOffset:size>65536 ? size-65536 : 0];
        NSData *data = [file readDataToEndOfFile];
        [file closeFile];
        NSString *log = [[[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] autorelease];
        NSDictionary *last = nil;
        for (NSString *line in [[log componentsSeparatedByString:@"\n"] reverseObjectEnumerator]) {
            if (!line.length) continue;
            id evt = [NSJSONSerialization JSONObjectWithData:[line dataUsingEncoding:NSUTF8StringEncoding] options:0 error:NULL];
            if ([evt isKindOfClass:NSDictionary.class] && [evt[@"stage"] isKindOfClass:NSString.class]) {
                last = evt; break;
            }
        }
        if ([log hasSuffix:@"\n"]) biOffset = size;
        NSString *stage = last[@"stage"];
        NSString *detail = last[@"detail"];
        double percent = [last[@"percent"] doubleValue];
        if (!active) {
            if (biConversion.terminationStatus==0 && [stage isEqual:@"ready"]) {
                percent=100;
            } else if (biStopping) {
                stage=@"cancelled"; detail=biMeasuring ? @"Benchmark stopped" : @"Conversion stopped";
            } else if (![stage isEqual:@"error"]) {
                stage=@"error"; detail=biMeasuring?@"Benchmark stopped before publishing. Check the local .work/conversions log.":@"Conversion stopped before completion. See the local .work/conversions log.";
            }
        } else if (!last || biStopping) {
            return 0;
        } else if ([stage isEqual:@"ready"] || [stage isEqual:@"error"]) {
            return 0; // Only announce the new pack after process exit.
        }
        size_t n = bi_conversion_json(stage, detail, percent, biOutput, out, cap);
        if (!active) bi_conversion_end();
        return n;
    }
}

void bi_stop_conversion(void) {
    @autoreleasepool {
        // SIGINT lets the converter unwind its temporary model directory.
        if (biConversion.running && !biStopping) {
            biStopping = YES;
            @try { [biConversion interrupt]; } @catch (NSException *e) { (void)e; }
        }
    }
}
