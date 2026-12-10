// Shows the text of a footnote in a small box when the pointer or the
// keyboard focus is on its mark, so the reader does not have to jump away.
document.addEventListener("DOMContentLoaded", function () {
  var box = document.createElement("div");
  box.className = "footnote-preview";
  box.setAttribute("role", "tooltip");
  box.hidden = true;
  document.body.appendChild(box);

  function show(ref) {
    var id = decodeURIComponent((ref.getAttribute("href") || "").slice(1));
    var note = id && document.getElementById(id);
    if (!note) return;
    var copy = note.cloneNode(true);
    copy.querySelectorAll(".label, .backrefs").forEach(function (n) {
      n.remove();
    });
    box.replaceChildren.apply(box, Array.from(copy.childNodes));
    box.hidden = false;

    var r = ref.getBoundingClientRect();
    var w = box.offsetWidth;
    var left = Math.min(Math.max(8, r.left + r.width / 2 - w / 2), window.innerWidth - w - 8);
    var top = r.bottom + 6;
    if (top + box.offsetHeight > window.innerHeight - 8) {
      top = r.top - box.offsetHeight - 6; // no room below: put it above
    }
    box.style.left = left + window.scrollX + "px";
    box.style.top = top + window.scrollY + "px";
  }

  function hide() {
    box.hidden = true;
  }

  document.querySelectorAll("a.footnote-reference").forEach(function (ref) {
    ref.addEventListener("mouseenter", function () { show(ref); });
    ref.addEventListener("focus", function () { show(ref); });
    ref.addEventListener("mouseleave", hide);
    ref.addEventListener("blur", hide);
  });
});
