for (const button of document.querySelectorAll("[data-copy]")) {
  const value = button.getAttribute("data-copy")
  if (!value) continue
  const label = button.textContent || "copy"
  let timer = 0
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(value)
      button.textContent = "copied"
      button.setAttribute("data-copied", "1")
      clearTimeout(timer)
      timer = window.setTimeout(() => {
        button.textContent = label
        button.removeAttribute("data-copied")
      }, 1600)
    } catch {
      // Clipboard API unavailable; the command remains selectable text.
    }
  })
}
