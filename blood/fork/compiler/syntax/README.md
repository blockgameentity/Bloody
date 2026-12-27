# Blood's syntax tree, in Blood

`ast.blood` declares the AST types: `Type` and its parts, and `Expr`, `ExprKind`, `Pattern` and
theirs. `Literal`, `DefRef`, `Param` and the other `syntax.hand` leaves are still written by hand.
Stored quote trees and their holes are declared here too.

`items.blood` defines the canonical `AttrArg` and `AttrValue` payloads. `surface.blood` holds
parsed declarations (`SurfaceItem`, `SurfaceItemKind`) and other surface-syntax shapes.
`parse.blood` and `parse/**/*.blood` hold the lexer, token tables and recursive-descent parser.

`canon.blood` is the canonical wire's one deriver: `@derive(syntax.Canon)` on a family turns it
into its rows, build and split, with `codec:` naming a field's codec and `skip:` marking a
Blood-only last variant. `nodes.blood` holds the `std.meta` projection's names, the one place they
are decided.

Variants are in canonical tag order (a variant's tag is its position) and fields in wire order;
reordering either can change the `DefHash` of definitions that use the affected encodings.

| Schema | Wire |
| --- | --- |
| a variant, in tag order | a variant, and its canonical tag (its position) |
| a field, in wire order | a field, and its place in the variant's row |
| `@syntax.Canon(codec: "..")` on a field | the codec its row names |
| `@syntax.Canon(skip: true)` on a last variant | no wire value; its tag selects an `Unsupported` row |
| `syntax.hand.Literal` | a leaf written by hand |
