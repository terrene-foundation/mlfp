-- Speaker notes put labels such as "**Transition**:" on a line of their own
-- without an empty line before them. Keep that line break in the PDF.
function Inlines(inlines)
  for i = 1, #inlines - 1 do
    local label = inlines[i + 1]
    if inlines[i].t == "SoftBreak" and label.t == "Strong" then
      local after = inlines[i + 2]
      if pandoc.utils.stringify(label):match(":$")
        or (after and after.t == "Str" and after.text:match("^:")) then
        inlines[i] = pandoc.LineBreak()
      end
    end
  end
  return inlines
end

-- A listing of more than 30 lines may continue on the next page (print.css
-- keeps shorter ones together). Without this, long listings leave empty pages.
function CodeBlock(code)
  local _, lines = code.text:gsub("\n", "")
  if lines >= 30 then
    code.classes:insert("long")
    return code
  end
end
