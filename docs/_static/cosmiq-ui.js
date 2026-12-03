/* Small fixes that replace what the PyData theme and Sphinx write into the page with the
 * website's wording (the founder's sweep, 15 Nov). CSS can't change text, so this does:
 *
 * - the search fields say "Search the docs", not "Search the docs ...";
 * - the search page says "12 results for “emulator”", not Sphinx's "Search finished, found 12
 *   pages matching the search query.", and each result's kind ("Python module, in
 *   cosmiq.emulator") loses its brackets and sits under the title;
 * - the version menu: the theme fills it from the live site's switcher.json. Where that can't be
 *   fetched (a local preview, or before the site is served) the menu was empty; it now falls
 *   back to this build's own copy, and gives way if the theme's list arrives later;
 * - API pages drop "Bases: object" (every class has it; other bases stay). */
(function () {
  "use strict";
  // Sphinx declares it with `const`, so it is a global name, not a property of window.
  var OPTS = typeof DOCUMENTATION_OPTIONS !== "undefined" ? DOCUMENTATION_OPTIONS : {};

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

  function versionMenu() {
    var menus = document.querySelectorAll(".version-switcher__menu");
    var buttons = document.querySelectorAll(".version-switcher__button");
    if (!menus.length || !buttons.length) return;
    var root = document.documentElement.dataset.content_root || "";
    var page = (OPTS.pagename || "index") + ".html";
    var match = OPTS.theme_switcher_version_match;

    function themeFilled(menu) {
      return Array.prototype.some.call(menu.children, function (a) { return !a.dataset.ioFallback; });
    }

    function fill(entries) {
      var preferredMatch = entries.some(function (e) { return e.preferred && e.version === match; });
      var marked = false;
      menus.forEach(function (menu) {
        if (themeFilled(menu) || menu.children.length) return;
        entries.forEach(function (e) {
          var a = document.createElement("a");
          a.className = "dropdown-item list-group-item list-group-item-action py-1";
          a.setAttribute("role", "option");
          a.href = e.url + page;
          a.dataset.ioFallback = "1";
          var span = document.createElement("span");
          span.textContent = e.name || e.version;
          a.appendChild(span);
          var active = preferredMatch ? e.preferred : (!marked && e.version === match);
          if (active) { a.classList.add("active"); marked = true; }
          menu.appendChild(a);
        });
        // If the theme's list arrives after all, it wins.
        new MutationObserver(function () {
          if (!themeFilled(menu)) return;
          menu.querySelectorAll("[data-io-fallback]").forEach(function (a) { a.remove(); });
        }).observe(menu, { childList: true });
      });
    }

    var loaded = false;
    function fallback() {
      if (loaded) return;
      var empty = Array.prototype.every.call(menus, function (m) { return !m.children.length; });
      if (!empty) return;
      loaded = true;
      fetch(root + "_static/switcher.json")
        .then(function (r) { return r.ok ? r.json() : []; })
        .then(fill)
        .catch(function () {});
    }
    buttons.forEach(function (b) { b.addEventListener("click", fallback); });
    window.addEventListener("load", function () { window.setTimeout(fallback, 1500); });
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
    versionMenu();
    basesObject();
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", run);
  } else {
    run();
  }
})();
