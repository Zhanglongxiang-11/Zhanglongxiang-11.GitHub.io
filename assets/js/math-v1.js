/* KaTeX runs only inside article content. Supports both current and older Kramdown MathJax output. */
(function () {
  "use strict";
  var article = document.querySelector("article.prose");
  if (!article || typeof window.katex === "undefined" || !window.renderMathInElement) return;
  function cleanTex(tex) {
    return tex.replace(/^\s*\\begin\{displaymath\}([\s\S]*?)\\end\{displaymath\}\s*$/, "$1");
  }
  var opts = {
    throwOnError: false,
    trust: false,
    strict: "ignore",
    output: "htmlAndMathml",
    preProcess: cleanTex,
    delimiters: [
      { left: "\\[", right: "\\]", display: true },
      { left: "\\(", right: "\\)", display: false },
      { left: "$$", right: "$$", display: true },
      { left: "\\begin{displaymath}", right: "\\end{displaymath}", display: true }
    ],
    ignoredTags: ["script","noscript","style","textarea","pre","code","option","kbd","samp"],
    ignoredClasses: ["katex", "no-math"]
  };
  /* Old versions of Kramdown emit script elements instead of TeX delimiters. */
  article.querySelectorAll('script[type^="math/tex"]').forEach(function (node) {
    var display = /mode\s*=\s*display/.test(node.getAttribute("type") || "");
    var target = document.createElement(display ? "div" : "span");
    var source = node.textContent;
    node.replaceWith(target);
    try {
      window.katex.render(cleanTex(source), target, Object.assign({}, opts, {displayMode: display}));
    } catch (_) {
      target.textContent = source;
      target.className = "math-source-error";
    }
  });
  window.renderMathInElement(article, opts);
  function labelScrollers() {
    article.querySelectorAll(".katex-display").forEach(function (el) {
      if (el.scrollWidth > el.clientWidth + 2) {
        el.tabIndex = 0;
        el.setAttribute("role", "region");
        el.setAttribute("aria-label", "可横向滚动的数学公式");
      } else {
        el.removeAttribute("tabindex");
        el.removeAttribute("role");
        el.removeAttribute("aria-label");
      }
    });
  }
  labelScrollers();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(labelScrollers);
  window.addEventListener("resize", labelScrollers, {passive: true});
}());
