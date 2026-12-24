#import "ANEBlobResolver.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

static ANEGraphArgument *findCall(ANEGraphArgument *argument,
                                  NSString *calleeName) {
    if (!argument) return nil;
    if (argument.kind == ANEGraphArgumentKindCall &&
        [argument.calleeName isEqualToString:calleeName]) return argument;
    for (ANEGraphNamedArgument *child in argument.callArguments) {
        ANEGraphArgument *found = findCall(child.value, calleeName);
        if (found) return found;
    }
    for (ANEGraphArgument *child in argument.elements) {
        ANEGraphArgument *found = findCall(child, calleeName);
        if (found) return found;
    }
    return nil;
}

static NSString *scalarText(ANEGraphArgument *argument) {
    if (!argument) return nil;
    if (argument.text) return argument.text;
    if (argument.kind == ANEGraphArgumentKindCall &&
        argument.callArguments.count == 1)
        return scalarText(argument.callArguments[0].value);
    return nil;
}

static void emitError(ANEDiagnosticEngine *diagnostics, NSString *code,
                      NSString *message, ANESourceRange range) {
    [diagnostics emitSeverity:ANEDiagnosticSeverityError code:code
                      message:message range:range];
}

static BOOL rangeFits(NSUInteger offset, NSUInteger length, NSUInteger limit) {
    return offset <= limit && length <= limit - offset;
}

// Reads up to `length` bytes at `offset`. Less than that means the file ended
// early (errno 0) or a read failed (errno set).
static size_t readAt(int file, void *into, size_t length, uint64_t offset) {
    size_t done = 0;
    while (done < length) {
        // macOS refuses a single read above INT_MAX bytes.
        const size_t want = std::min<size_t>(length - done, 1u << 30);
        const ssize_t got = pread(file, static_cast<uint8_t *>(into) + done, want,
                                  static_cast<off_t>(offset + done));
        if (got > 0) { done += static_cast<size_t>(got); continue; }
        if (got < 0 && errno == EINTR) continue;
        if (got == 0) errno = 0;
        break;
    }
    return done;
}

static void emitShortRead(ANEDiagnosticEngine *diagnostics, NSString *path,
                          size_t got, size_t wanted, uint64_t offset,
                          ANESourceRange range) {
    const char *why = errno ? strerror(errno) : "the file ended early";
    emitError(diagnostics, @"ane.model.blob-read",
        [NSString stringWithFormat:
            @"read %llu of %llu bytes at offset %llu of model blob '%@': %s",
            (unsigned long long)got, (unsigned long long)wanted,
            (unsigned long long)offset, path, why], range);
}

static NSData *loadBlob(ANEGraphArgument *blob, NSUInteger expectedBytes,
                        NSURL *modelRoot,
                        ANEDiagnosticEngine *diagnostics) {
    NSString *path = scalarText(blob.namedArguments[@"path"].value);
    NSString *offsetText = scalarText(blob.namedArguments[@"offset"].value);
    if (![path hasPrefix:@"@model_path/"] || !offsetText) {
        emitError(diagnostics, @"ane.model.invalid-blob-reference",
                  @"BLOBFILE requires @model_path and an integer offset",
                  blob.range);
        return nil;
    }
    NSString *rootPath = modelRoot.URLByStandardizingPath.path;
    NSString *relative = [path substringFromIndex:@"@model_path/".length];
    NSString *candidate = [[rootPath stringByAppendingPathComponent:relative]
        stringByStandardizingPath];
    NSString *rootPrefix = [rootPath stringByAppendingString:@"/"];
    if (![candidate hasPrefix:rootPrefix]) {
        emitError(diagnostics, @"ane.model.path-escape",
                  @"BLOBFILE path escapes model root", blob.range);
        return nil;
    }
    // Read only the chunk header and the payload: every constant comes here, and
    // one weight file holds many. A mapping would turn a file that shrinks
    // during the compile into SIGBUS. Without O_NONBLOCK, opening a FIFO waits
    // for a writer before fstat can refuse it.
    struct File {
        int descriptor;
        ~File() { if (descriptor >= 0) close(descriptor); }
    } file{open(candidate.fileSystemRepresentation, O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
    struct stat status;
    if (file.descriptor < 0 || fstat(file.descriptor, &status) != 0 ||
        !S_ISREG(status.st_mode)) {
        emitError(diagnostics, @"ane.model.missing-blob",
            [NSString stringWithFormat:@"cannot read model blob '%@'", candidate],
            blob.range);
        return nil;
    }
    const NSUInteger fileLength = (NSUInteger)status.st_size;
    unsigned long long parsedOffset = strtoull(offsetText.UTF8String, NULL, 0);
    uint8_t header[24];
    if (parsedOffset > NSUIntegerMax ||
        !rangeFits((NSUInteger)parsedOffset, sizeof(header), fileLength)) {
        emitError(diagnostics, @"ane.model.blob-header-range",
                  @"BLOBFILE chunk header exceeds the file", blob.range);
        return nil;
    }
    size_t got = readAt(file.descriptor, header, sizeof(header), parsedOffset);
    if (got != sizeof(header)) {
        emitShortRead(diagnostics, candidate, got, sizeof(header), parsedOffset,
                      blob.range);
        return nil;
    }
    uint32_t magic = 0;
    uint64_t payloadLength = 0;
    uint64_t payloadOffset = 0;
    memcpy(&magic, header, sizeof(magic));
    memcpy(&payloadLength, header + 8, sizeof(payloadLength));
    memcpy(&payloadOffset, header + 16, sizeof(payloadOffset));
    if (magic != 0xDEADBEEFu || payloadLength < expectedBytes ||
        payloadOffset > NSUIntegerMax ||
        !rangeFits((NSUInteger)payloadOffset, expectedBytes, fileLength)) {
        emitError(diagnostics, @"ane.model.invalid-blob-header",
                  @"BLOBFILE subheader has invalid magic, size, or payload offset",
                  blob.range);
        return nil;
    }
    void *payload = malloc(std::max<size_t>(expectedBytes, 1));
    if (!payload) {
        emitError(diagnostics, @"ane.model.blob-read",
            [NSString stringWithFormat:@"no memory for %llu bytes of model blob '%@'",
                (unsigned long long)expectedBytes, candidate], blob.range);
        return nil;
    }
    got = readAt(file.descriptor, payload, expectedBytes, payloadOffset);
    if (got != expectedBytes) {
        emitShortRead(diagnostics, candidate, got, expectedBytes, payloadOffset,
                      blob.range);
        free(payload);
        return nil;
    }
    return [NSData dataWithBytesNoCopy:payload length:expectedBytes freeWhenDone:YES];
}

@implementation ANEBlobResolver

+ (NSData *)loadConstantForOperation:(ANEGraphOperation *)operation
                        expectedBytes:(NSUInteger)expectedBytes
                             modelRoot:(NSURL *)modelRoot
                           diagnostics:(ANEDiagnosticEngine *)diagnostics {
    NSString *payload = [operation.operationName isEqualToString:@"constexpr_affine_dequantize"]
        ? @"quantized_data" : @"val";
    ANEGraphArgument *blob = findCall(operation.attributes[payload], @"BLOBFILE");
    if (!blob) {
        emitError(diagnostics, @"ane.model.missing-blob-reference",
                  @"constant has no BLOBFILE payload", operation.range);
        return nil;
    }
    return loadBlob(blob, expectedBytes, modelRoot, diagnostics);
}

+ (NSData *)loadBlobInArgument:(ANEGraphArgument *)argument
                 expectedBytes:(NSUInteger)expectedBytes
                      modelRoot:(NSURL *)modelRoot
                    diagnostics:(ANEDiagnosticEngine *)diagnostics
                          range:(ANESourceRange)range {
    ANEGraphArgument *blob = findCall(argument, @"BLOBFILE");
    if (!blob) {
        emitError(diagnostics, @"ane.model.missing-blob-reference",
                  @"attribute has no BLOBFILE payload", range);
        return nil;
    }
    return loadBlob(blob, expectedBytes, modelRoot, diagnostics);
}
@end
