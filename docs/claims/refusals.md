# Refusal codes

A request cosmiq can't stand behind is refused before it runs, with an error whose message
starts with its code: `[BLK_SIZE] ...`. The table is generated from the registry
(`cosmiq._errors.REFUSALS`) at each build, by the same code as the table in
[The emulator](../emulator.md#the-refusal-codes).

**The kinds**, as the registry defines them:

- **UNTESTED:** the same code computes the whole request, but there's no accuracy evidence.
- **FAILED:** tested under rules written first, and it missed its rule; the table gives the
  measured value against the rule.
- **NOT_IMPLEMENTED:** the code would drop, ignore or mangle part of the request.
- **INVALID:** known to break, by measurement or by arithmetic.
- **LIMIT:** memory or a hardware budget.
- **MISUSE:** a wrong argument.

UNTESTED and FAILED codes marked "yes" can be bypassed with
`cq.Emulator(..., unverified="your reason")`: the result then reports `verified=False`, and no
accuracy claim applies to it ([Unverified mode](../emulator.md#unverified-mode-stages-6c-1-and-6c-2)).
"no (v0.1)" marks the tensor space's untested codes, held hard in v0.1. The other kinds are never
bypassed; their line names the fix.

The digital path's, the library's and QEC's codes are listed in their guides too
([digital](../digital.md#what-is-refused-and-why), [library](../library.md#refusals),
[QEC](../qec.md)).

```{cosmiq-refusal-table}
```
