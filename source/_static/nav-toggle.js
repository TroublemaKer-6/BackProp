// Adds a button that hides or shows the left navigation on wide screens.
// The choice is kept in localStorage so it stays the same across pages.
(function () {
  var KEY = "paper-notes-nav-hidden";
  var root = document.documentElement;

  function stored() {
    try {
      return localStorage.getItem(KEY) === "1";
    } catch (e) {
      return false;
    }
  }

  function apply(hidden, button) {
    root.classList.toggle("nav-hidden", hidden);
    if (button) {
      // Shown: the button is part of the navigation. Hidden: the navigation
      // is not drawn, so the button moves to the page corner.
      var home = document.querySelector(".sidebar-sticky");
      var parent = hidden || !home ? document.body : home;
      if (button.parentNode !== parent) parent.appendChild(button);
      button.classList.toggle("nav-toggle--floating", parent === document.body);
      button.textContent = hidden ? "›" : "‹";
      button.title = hidden ? "Show navigation" : "Hide navigation";
      button.setAttribute("aria-label", button.title);
      button.setAttribute("aria-pressed", String(hidden));
    }
  }

  apply(stored(), null); // before first paint, to avoid a flash

  document.addEventListener("DOMContentLoaded", function () {
    var button = document.createElement("button");
    button.type = "button";
    button.className = "nav-toggle";
    apply(stored(), button);
    button.addEventListener("click", function () {
      var hidden = !root.classList.contains("nav-hidden");
      apply(hidden, button);
      try {
        localStorage.setItem(KEY, hidden ? "1" : "0");
      } catch (e) {
        /* storage blocked: the choice lasts for this page only */
      }
    });
  });
})();

// Long navigation titles are cut with "..." in CSS; put the full title in
// the tooltip. Also add a handle on the navigation's right edge: drag it to
// change the width, double-click it to go back to the default.
(function () {
  var KEY = "paper-notes-nav-width";
  var MIN = 160;
  var MAX = 560;
  var root = document.documentElement;

  function setWidth(px) {
    if (px) {
      root.style.setProperty("--nav-width", px + "px");
    } else {
      root.style.removeProperty("--nav-width");
    }
  }

  try {
    var saved = parseInt(localStorage.getItem(KEY), 10);
    if (saved >= MIN && saved <= MAX) setWidth(saved);
  } catch (e) {
    /* storage blocked: use the default width */
  }

  function save(px) {
    try {
      if (px) localStorage.setItem(KEY, String(px));
      else localStorage.removeItem(KEY);
    } catch (e) {
      /* storage blocked: the width lasts for this page only */
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll(".sidebar-tree .reference").forEach(function (a) {
      a.title = a.textContent.trim();
    });

    var drawer = document.querySelector(".sidebar-drawer");
    var container = document.querySelector(".sidebar-container");
    if (!drawer || !container) return;
    var handle = document.createElement("div");
    handle.className = "nav-resizer";
    handle.title = "Drag to resize. Double-click to reset.";
    drawer.appendChild(handle);

    var startX = 0;
    var startWidth = 0;
    var width = 0;

    function move(e) {
      width = Math.round(Math.min(MAX, Math.max(MIN, startWidth + e.clientX - startX)));
      setWidth(width);
    }
    function stop() {
      handle.classList.remove("dragging");
      root.classList.remove("nav-resizing");
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", stop);
      if (width) save(width);
    }
    handle.addEventListener("pointerdown", function (e) {
      e.preventDefault();
      startX = e.clientX;
      startWidth = container.getBoundingClientRect().width;
      width = 0;
      handle.classList.add("dragging");
      root.classList.add("nav-resizing");
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", stop);
    });
    handle.addEventListener("dblclick", function () {
      setWidth(null);
      save(null);
    });
  });
})();
