"use strict";
// Applies a saved light/dark choice before the page is drawn, so the page does not flash.
// Without one, the page follows the system setting (see style.css).
(function () {
  try {
    const saved = localStorage.getItem("uniguard-theme");
    if (saved === "light" || saved === "dark") document.documentElement.dataset.theme = saved;
  } catch (e) {
    // storage blocked (private window, file:// page): follow the system setting
  }
})();
