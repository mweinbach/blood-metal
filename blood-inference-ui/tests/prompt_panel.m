// Run independently of the user's windows. Every event below is scoped to
// this test process's own modal prompt and its temporary NSTextView.
#import <AppKit/AppKit.h>
#include <assert.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

extern size_t bi_edit_prompt(const uint8_t *, size_t, uint8_t *, size_t);

static size_t exercise(NSString *replacement, int button, uint8_t *dst, size_t capacity) {
    NSString *initial=@"Before\n👩‍💻";
    [[NSRunLoop mainRunLoop] addTimer:
        [NSTimer timerWithTimeInterval:0.16 repeats:NO block:^(NSTimer *timer) {
            (void)timer;
            NSWindow *window=NSApp.modalWindow;
            id responder=window.firstResponder;
            assert([responder isKindOfClass:NSTextView.class]);
            NSTextView *edit=(NSTextView *)responder;
            assert([edit.string isEqualToString:initial] && !edit.richText);
            assert(edit.allowsUndo && !edit.automaticQuoteSubstitutionEnabled);
            [edit selectAll:nil];
            [edit insertText:replacement replacementRange:edit.selectedRange];
            assert([edit.string isEqualToString:replacement]);
            [edit.undoManager undo];
            assert([edit.string isEqualToString:initial]);
            [edit.undoManager redo];
            assert([edit.string isEqualToString:replacement]);
            [NSApp stopModalWithCode:button];
        }] forMode:NSModalPanelRunLoopMode];
    return bi_edit_prompt((const uint8_t *)initial.UTF8String,
                          [initial lengthOfBytesUsingEncoding:NSUTF8StringEncoding],dst,capacity);
}

int main(void) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        [NSApp finishLaunching];
        uint8_t dst[256]={0};
        NSString *after=@"let x = \"abc\"\n\tassert x == \"abc\"\n🧑🏿‍🚀";
        size_t len=[after lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
        assert(exercise(after,NSAlertFirstButtonReturn,dst,sizeof(dst))==len+1);
        assert(memcmp(dst,after.UTF8String,len)==0);
        assert(exercise(@"cancelled",NSAlertSecondButtonReturn,dst,sizeof(dst))==0);
        assert(memcmp(dst,after.UTF8String,len)==0);
        assert(exercise(@"",NSAlertFirstButtonReturn,dst,sizeof(dst))==1);
        assert(exercise(after,NSAlertFirstButtonReturn,dst,7)==9);
        puts("Prompt panel passed Unicode, multiline, undo, redo, cancel, clear and bounds checks.");
    }
    return 0;
}
