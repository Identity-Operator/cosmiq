/* The page's actions, in one row right under its title (the founder's review, 15 Nov).
 *
 * Tutorials already carry their run buttons under the title (`.cosmiq-run`: Open in Code Studio,
 * Open in Colab, Script (.py), Notebook (.ipynb)); every page has "Edit on GitHub" in the right
 * column. This moves "Edit on GitHub" into that row (or starts the row on pages without one) and
 * removes it from the column, so all of a page's actions sit together at the top. */
(function () {
  function run() {
    var article = document.querySelector(".bd-article");
    if (!article) return;
    var h1 = article.querySelector("h1");
    var edit = document.querySelector(".tocsection.editthispage a, .editthispage a");
    if (!h1) return;

    var row = article.querySelector(".cosmiq-run");
    if (!row) {
      if (!edit) return;
      row = document.createElement("div");
      row.className = "cosmiq-run";
      h1.insertAdjacentElement("afterend", row);
    }
    row.classList.add("io-page-actions");

    if (edit) {
      var link = document.createElement("a");
      link.className = "cosmiq-run-edit";
      link.href = edit.getAttribute("href");
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = "Edit on GitHub";
      row.appendChild(link);
      var holder = edit.closest(".editthispage") || edit;
      holder.remove();
    }
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", run);
  } else {
    run();
  }
})();
