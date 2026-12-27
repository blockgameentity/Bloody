-- Checks the indentation. Run it from the root of the repository:
--   nvim --clean --headless --cmd 'set rtp^=editors/nvim' -l editors/nvim/test/indent.lua
-- Every text gets a tab for the indentation of its code, and `gg=G` has to put it right. If no
-- string in it spans lines, typing it has to give the same. In the texts below, `|` stands before a
-- line that starts in a string: it keeps its spaces and tabs.
local cases = {
  strings = [==[
fn strings(n: u64) {
    let block = """
|        a ${h("}")} 5" $${
|        \"""
|          // no comment
|        """
    let hole = "a ${if n > 1 { "}" } else { "{" }} match {
|	a tab "
    let raw = r##"
|  "# \" ${
|"##
    let bytes = b"${ \" {"
    let tags = [r#b"${h("}")}", r#r"\" {"]
    let quote = '"'
    see(n) // it's a "comment" {
}]==],
  -- What follows a string that spans lines, and code in one.
  spans = [==[
fn spans(n: u64, needs: u64) -> bool {
    let a =
        """
|        a
|        """
    let b = """
|        ${if n > 1 { "}" } else { "{" }} ${
            n
        } and ${n
            + 1}
|        """
        .len
    let c = match n {
        1 =>
            """
|            one
|            """
        _ => "other"
    }
    let d = "${
        needs
            + 1
    }"
    if d == "
|else " {
        see(d)
    } else if d == "
|catch " {
        see(d)
    }
    let e = "${g(n)?}
|  " catch {
        _ => "none"
    }
    let true = e == """
|        a
|        """ else {
        return false
    }
    a ==
        "
|  ${
      if n > 1 {
          "}"
      } else {
          "{"
      }
  }" || """
|        a
|        """ ==
        c
}]==],
  headers = [==[
@inline
pub fn header(
    path: str,
    n: u64,
) -> str
    needs { std.sys.Fs }
    fails { std.sys.IoError } {
    let text = try {
        see(g(n)?)
        std.sys.Fs.read_text(path)?
    } catch {
        std.NotFound {} => "",
        _ => ?
        // done
    }
    text
        .trim()
        .to_owned()
}]==],
  statements = [==[
test "a match in the name" {
    let x: i64 = f(g(
        1,
        2,
    ))
    let y = Pair {
        a: x,
        b: [
            1, 2,
            3,
        ],
    }
    if x > 1
        && y.a > 2 {
        x = 2
    } else if x < 0 {
        x = 3
    }
    if is_match {
        let z = either(
            || -> i64 { 0 },
            || -> i64 { 1 },
        )
        if z == 0 {
            each(xs) { x =>
                see(x)
            }
        }
    }
    let least = x / 2
        - 1
    let most =
        // why

        x
    -x
}]==],
  branches = [==[
fn branches(a: bool) -> u64 {
    if a { see(1) }
    // or
    else { see(2) }
    let b = if a { 1 }
        else {
            2
        }
    let c = try { g(b)? }
        catch {
            _ => 0,
        }
    b + c
}]==],
  arms = [==[
fn arms(o: Option<u64>, a: bool, b: bool) -> u64 {
    let n = match "${f(a)}" {
        "true"
        | "false" => 1,
        _ => 2,
    }
    n + match o {
        .Some(n)
            if n > 1
            && a
            || b => n,
        .Some(_)
        | .None => {
            if a {
                return 1
            }
            2
        }
    }
        + match a {
            true => 1,
            false => 2,
        }
}]==],
}

-- Every operator at the start of a line, at the end of one, and alone. What follows a "value"
-- operator is laid out like a statement of its own.
for next, words in pairs({
  rest = "is -> ?? || && | & ^ == != < <= > >= << >> + - * / %",
  value = "= => += -= *= /= %= &= |= ^= <<= >>=",
}) do
  local after = "\n        b\n        " .. (next == "value" and "    && c" or "&& c")
  for word in words:gmatch("%S+") do
    for name, text in pairs({
      ["line that starts with "] = "\n        " .. word .. " b",
      ["line that ends with "] = " " .. word .. after,
      ["line with only "] = "\n        " .. word .. " //" .. after,
    }) do
      cases[name .. word] = "fn f() {\n    a" .. text .. "\n    d\n}"
    end
  end
end
-- The words of a header count at the start of a line, and not at the end of one.
for word in ("needs fails requires ensures where"):gmatch("%S+") do
  cases["line that starts with " .. word] = ("fn f()\n    %s a {\n    b\n}"):format(word)
  cases["line that ends with " .. word] = ("fn f() {\n    a = %s\n    b\n}"):format(word)
end

for path in vim.fs.dir("skills/blood/examples", { depth = 9 }) do
  if path:find("%.blood$") then
    cases[path] = table.concat(vim.fn.readfile("skills/blood/examples/" .. path), "\n")
  end
end

vim.o.showmode = false
local checked, wrong = 0, 0
local function check(what, want, got)
  checked = checked + 1
  if got == want then return end
  wrong = wrong + 1
  print(("%s\n  want %q\n  got  %q"):format(what, tostring(want), tostring(got)))
end
local function new_buffer() vim.cmd("enew! | runtime! ftplugin/blood.lua indent/blood.lua") end

for name, text in pairs(cases) do
  local want, tabbed, typed, spans = {}, {}, {}, false
  for i, line in ipairs(vim.split(text, "\n")) do
    local kept, code = line:match("^|(.*)"), vim.trim(line)
    want[i], tabbed[i], typed[i], spans = kept or line, kept or "\t" .. code, code, spans or kept
  end
  for _, how in ipairs(spans and { "gg=G" } or { "gg=G", "typed" }) do
    new_buffer()
    if how == "typed" then
      vim.api.nvim_feedkeys("i" .. table.concat(typed, "\r") .. "\27", "ntx", true)
    else
      -- The first line comes last, to see that a change moves the lines below it.
      vim.api.nvim_buf_set_lines(0, 0, -1, false, vim.list_slice(tabbed, 2))
      vim.cmd("silent normal! gg=G")
      vim.api.nvim_buf_set_lines(0, 0, 0, false, { tabbed[1] })
      vim.cmd("silent normal! gg=G")
    end
    for i, line in ipairs(vim.api.nvim_buf_get_lines(0, 0, -1, false)) do
      check(("%s, %s, line %d"):format(name, how, i), want[i], line)
    end
  end
end

-- 'preserveindent' keeps the tabs in a string. Afterwards it is again what the user made it.
for _, mine in ipairs({ false, true }) do
  new_buffer()
  vim.bo.preserveindent = mine
  vim.api.nvim_buf_set_lines(0, 0, -1, false, { 'let a = "b', '\tc"' })
  for _, keys in ipairs({ "G==", "gg==" }) do
    vim.cmd("silent normal! " .. keys)
    vim.wait(50) -- for what is scheduled
    check("tab in a string", '\tc"', vim.fn.getline(2))
    check("'preserveindent' after " .. keys, mine, vim.bo.preserveindent)
  end
end
print(("%d checks, %d wrong"):format(checked, wrong))
os.exit(wrong == 0 and 0 or 1)
