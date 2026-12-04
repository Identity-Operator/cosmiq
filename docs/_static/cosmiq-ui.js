/* Small fixes that replace what the PyData theme and Sphinx write into the page with the
 * website's wording (the founder's sweep, 15 Nov). CSS can't change text, so this does:
 *
 * - the search fields say "Search the docs", not "Search the docs ...";
 * - the search page says "12 results for “emulator”", not Sphinx's "Search finished, found 12
 *   pages matching the search query.", and each result's kind ("Python module, in
 *   cosmiq.emulator") loses its brackets and sits under the title;
 * - API pages drop "Bases: object" (every class has it; other bases stay). */
(function () {
  "use strict";

  function placeholders() {
    document.querySelectorAll("form.bd-search input[name=q]").forEach(function (input) {
      input.setAttribute("placeholder", "Search the docs");
      input.setAttribute("aria-label", "Search the docs");
    });
  }

  function searchPage() {
    var out = document.getElementById("search-results");
    if (!out) return;
    var query = new URLSearchParams(window.location.search).get("q") || "";
    var quoted = "“" + query.trim() + "”";

    function tidy() {
      var summary = out.querySelector("p.search-summary");
      if (summary && !summary.dataset.ioDone) {
        var text = summary.textContent;
        var found = text.match(/found (one|\d+) pages?/);
        if (found) {
          var n = found[1] === "one" ? 1 : parseInt(found[1], 10);
          summary.textContent = n + (n === 1 ? " result for " : " results for ") + quoted;
          summary.dataset.ioDone = "1";
        } else if (/did not match/.test(text)) {
          summary.textContent = "No results for " + quoted + ". Check the spelling, or try fewer words.";
          summary.dataset.ioDone = "1";
        }
      }
      out.querySelectorAll("ul.search > li > span:not(.io-search-kind)").forEach(function (kind) {
        var first = kind.firstChild;
        var last = kind.lastChild;
        if (!first || first.nodeType !== 3 || first.nodeValue.indexOf(" (") !== 0) return;
        first.nodeValue = first.nodeValue.slice(2);
        if (last && last.nodeType === 3 && /\)$/.test(last.nodeValue)) {
          last.nodeValue = last.nodeValue.slice(0, -1);
        }
        kind.classList.add("io-search-kind");
      });
    }
    new MutationObserver(tidy).observe(out, { childList: true, subtree: true, characterData: true });
    tidy();
  }

  function basesObject() {
    document.querySelectorAll(".bd-article dl.py.class > dd > p").forEach(function (p) {
      if (p.textContent.replace(/\s+/g, " ").trim() === "Bases: object") p.remove();
    });
  }

  // The two sidebar buttons (site navigation, "On this page") leave the header for a slim bar
  // at the top of the page (the founder's review, 3 Dec): in the header they sat beside the
  // wordmark. They are moved, not copied, so the theme's own click handlers still open them.
  function pageBar() {
    var container = document.querySelector(".bd-article-container");
    var buttons = [
      [document.querySelector(".bd-header button.primary-toggle"), "Contents"],
      [document.querySelector(".bd-header button.secondary-toggle"), "On this page"],
    ].filter(function (b) { return b[0]; });
    if (!container || !buttons.length) return;
    var bar = document.createElement("div");
    bar.className = "io-page-bar d-print-none";
    buttons.forEach(function (b) {
      var label = document.createElement("span");
      label.className = "io-label";
      label.textContent = b[1];
      b[0].appendChild(label);
      bar.appendChild(b[0]);
    });
    container.insertBefore(bar, container.firstChild);
  }

  function run() {
    pageBar();
    placeholders();
    searchPage();
    basesObject();
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", run);
  } else {
    run();
  }
})();
