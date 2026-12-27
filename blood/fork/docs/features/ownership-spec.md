# The ownership rules

Sixteen rules say what Blood's checker accepts and refuses. Read them once and you can predict its
answer. Rules 1–14 and 16 are built; rule 15 is a design that isn't.

The idea is Rust's: one writer or many readers, and a value has one owner. The difference is that
nobody writes a lifetime. For each function, the checker works out which places its result can point
into and which places it can change. Callers are checked against that summary, so an edit to a body
can make a caller fail, and the caller is rechecked in the same run.

The programs named below are in [`examples/ownership-spec/`](examples/ownership-spec/). Some are refused
on purpose, so [`docs/package.blood`](../package.blood) lists those as `unloaded`.

## Words

- A **place** is a local or a path into one: `g`, `g.name`, `rows[i].n`.
- An **owner** is the one binding that frees a value, after its last use. That can be before its block
  ends. A function declared `f(x: T)` borrows from it, `f(mut x: T)` can change it, and `f(move x: T)`
  takes it over, even if the call leaves out `move`. `.clone()` makes a second owner.
- A **view** is a read-only borrow of a place. `let w = v[0]` makes `w` a view of `v[0]`, and `w.clone()`
  copies the element. A `view T`, such as `view str`, and a slice `[T]` are views too, but cloning one
  only copies the borrow. For an owned copy, call `.to_owned()` on a `view T` or `.to_vec()` on a slice.
- A **holder** is anything that keeps a view: a local, a `view T` field, a `Vec<view T>` or a result.
- A view's **origins** are the places it may point into. The checker infers them. A signature can also
  name them: `-> view str from { a, b }`.

## The rules

### 1. A signature says what happens to each argument

A function can't write to a parameter it only reads (`cannot_mutate_immutable_borrow`) or move out of
one (`moved_read_param`). Say `mut` in the signature and at the call.
([`r1`](examples/ownership-spec/r1.blood), [`r1_no`](examples/ownership-spec/r1_no.blood))

### 2. A moved value is gone

After `keep(move s)`, reading `s` is `use_after_move` until you assign it again.
([`r2`](examples/ownership-spec/r2.blood))

### 3. A loan ends at the holder's last use

```blood
let w = v[0]
let n = w.len()
v.push("x")     // fine: w is never used again
```

Use `w` after the push and the push is `live_view`. ([`r3`](examples/ownership-spec/r3.blood))

### 4. A live view locks its place, not the places beside it

With a view of `g.name` live, you can write `g.score`. Writing `g.name` is `live_view`.
([`r4`](examples/ownership-spec/r4.blood), [`r4_refused`](examples/ownership-spec/r4_refused.blood))

### 5. A `mut` call conflicts only with what it can change

`advance(mut g)` changes only `g.score`, so a view of `g.name` survives the call. `rename(mut g)` changes
`g.name`, so the same view makes that call `live_view`. Rust refuses both.
([`r5`](examples/ownership-spec/r5.blood), [`r5_refused`](examples/ownership-spec/r5_refused.blood),
[`k_call`](examples/ownership-spec/k_call.blood))

### 6. An element is a place

`rows[i].n = 5` writes the element. `let r = rows[i]` is a view of it, and writing `rows[i].n` while `r`
is still used is `live_view`. **Assigning `r.n` changes your local copy and leaves `rows` alone.**
([`r6`](examples/ownership-spec/r6.blood))

### 7. Arguments finish before the call takes `mut`

`v.push(v.len())` and `v.push(wipe(mut v))` both work: the arguments run left to right, then `push` takes
`v`. The first argument must be a local, a `mut` parameter or a field of one. An element such as `xs[0]`,
or a `mut` argument in a later position, is locked from the start, so later arguments can't change it.

Passing the same place twice, once as `mut`, is `call_aliases` or `aliased_call_arguments`.
([`r7`](examples/ownership-spec/r7.blood))

### 8. A `mut` place can be empty for a while

You can move `p.a` out and put a new value back, without Rust's `mem::replace`. If any exit leaves it
empty, that's `mut_place_empty`. ([`r8`](examples/ownership-spec/r8.blood))

### 9. A moved struct is gone as a whole

After `move p` you can assign all of `p` again. Writing one field is `use_after_move`.
([`r9`](examples/ownership-spec/r9.blood))

### 10. Copy out of an element; don't move out of one

`keep(v[0].clone())` works. `keep(move v[0])` is `move_from_index`, because it would leave a hole in `v`.
Plain numbers and other `Copy` values just copy.
([`r10`](examples/ownership-spec/r10.blood), [`r10_no`](examples/ownership-spec/r10_no.blood))

### 11. A returned view stays tied to its source

```blood
fn pick(a: view str, b: view str, first: bool) -> view str {
    if first { a } else { b }
}
```

The caller can't change `a` or `b` while it uses the result. A view of a local can't be returned at all
(`view_escapes`).

A `-> str` result is only as free as what the body returns. `s.trim()`, `a.clone()` and new text are
owned. A slice such as `s[0..1]` still locks `s` in the caller; write `s[0..1].clone()` to return an
owned one. ([`r11`](examples/ownership-spec/r11.blood), [`r13_no`](examples/ownership-spec/r13_no.blood),
[`k_return`](examples/ownership-spec/k_return.blood))

### 12. An arena slice stays inside its block

A slice made under `provide { std.mem.Arena }` can't be returned or stored past the end of the block
(`region_escape_return`).
([`r12_ok`](examples/ownership-spec/r12_ok.blood), [`r12_no`](examples/ownership-spec/r12_no.blood))

### 13. A field can keep a view

Spell the type `view str` or `view Place`. The source stays locked while the struct is used, even after
you move or clone the struct.
([`k_field_view`](examples/ownership-spec/k_field_view.blood) keeps a view,
[`k_field`](examples/ownership-spec/k_field.blood) owns its value)

### 14. A `Vec` of views says so

`Vec<view str>` holds views; `std.text.split_views` returns one. `Vec<str>` holds only owned text:
`w.trim()` returns that and can go in, `w.trim_view()` is `type_mismatch`, and a borrowed parameter is
`convention_mismatch`. ([`k_vec`](examples/ownership-spec/k_vec.blood))

### 15. A capturing closure can't be kept yet

Pass a capturing closure straight to a call. A non-capturing closure that doesn't fail can be kept in a
local, field, enum payload or branch when given an expected `fn(...) -> ...` type. Keeping a capturing,
unannotated or `fails` closure literal in a local or field is refused as `unsupported closure`
(`unsup:closure`). A failing body is `undeclared_failure`; `const` and refined contexts are
`invalid_const_expression`. In the design, a closure is a struct of what it captures, and the
parameter says how it may be called: `f`, `mut f` or `move f`.
([`k_closure`](examples/ownership-spec/k_closure.blood))

### 16. A view can't outlive the block that owns its source

A `let` ends with its block. A view of it that is still used afterwards, through an outer local, a
container, a `mut` parameter, a result or a capture, is `view_escapes`. If nothing reads the view again,
it's allowed. `compiler/own/scope_escape_tests.blood` has the cases.

## Where a view can go

| Keep it | Allowed | Rule |
|---|---|---|
| in a local | until its last use | 3 |
| across a call that changes something else | yes | 5 |
| in a returned value | yes, and the caller's source stays locked | 11 |
| in a struct field | yes, as `view T` | 13 |
| in a `Vec` | yes, as `Vec<view T>` | 14 |
| in a stored closure | not yet | 15 |

One pattern that Rust refuses works here. Return a view from one branch, and change the source in the
other:

```blood
pub fn Names.first_or_add(mut n: Names) -> view str {
    if n.first() is Option.Some(v) { return v }
    n.vals.push("none")
    n.vals[0]
}
```

If you keep the `Option` in a local and look at it again after the `push`, the `push` is `live_view`.
