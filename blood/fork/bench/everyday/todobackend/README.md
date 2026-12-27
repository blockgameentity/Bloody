# todobackend

Todo-Backend REST API, XSS-escaped HTMX fragments, and a self-contained offline dark-mode TodoMVC
page built on `pkg/http` (`http.App`, CORS helpers), `pkg/html` (`html.Buffer`), `std.FieldPatch`,
and `pkg/sql` + `pkg/sql/sqlite`.

## Check, test, and run

From the repository root (after `blood load .`):

```sh
blood check bench/everyday/todobackend/
blood test bench/everyday/todobackend/todobackend_tests.blood
blood lint --json bench/everyday/todobackend/
blood build --dev bench.everyday.todobackend.main -o /tmp/todobackend
/tmp/todobackend
```

The server listens on `http://127.0.0.1:3000` and stores rows in `todos.db` in the current working directory. Open `http://127.0.0.1:3000` in a browser for the offline TodoMVC UI.

## Routes

- `GET /` — self-contained offline TodoMVC HTML page (talks to `/todos`)
- `GET /todos`, `POST /todos`, `DELETE /todos` — list, create, and clear todos (JSON)
- `GET /todos/{id}`, `PATCH /todos/{id}`, `DELETE /todos/{id}` — read, partial update, and delete a todo (JSON)
- `OPTIONS /todos`, `OPTIONS /todos/{id}` — CORS preflight
- `GET /htmx/todos`, `POST /htmx/todos`, `PATCH /htmx/todos/{id}/toggle`, `DELETE /htmx/todos/{id}` — escaped HTMX HTML fragments with out-of-band counter swaps
