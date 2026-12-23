// Parse the same base, AMS and bold-symbol vocabulary used in the lessons.
const {mathjax} = require('mathjax-full/js/mathjax.js');
const {TeX} = require('mathjax-full/js/input/tex.js');
const {SVG} = require('mathjax-full/js/output/svg.js');
const {liteAdaptor} = require('mathjax-full/js/adaptors/liteAdaptor.js');
const {RegisterHTMLHandler} = require('mathjax-full/js/handlers/html.js');
require('mathjax-full/js/input/tex/ams/AmsConfiguration.js');
require('mathjax-full/js/input/tex/newcommand/NewcommandConfiguration.js');
require('mathjax-full/js/input/tex/boldsymbol/BoldsymbolConfiguration.js');
const adapter = liteAdaptor();
RegisterHTMLHandler(adapter);
const doc = mathjax.document('', {
  InputJax: new TeX({packages: ['base','ams','newcommand','boldsymbol']}),
  OutputJax: new SVG({fontCache: 'none'})
});
const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
if (!cases.length) throw new Error('No expressions found');
for (const [where, tex, display] of cases) {
  const svg = adapter.outerHTML(doc.convert(tex, {display}));
  if (svg.includes('merror')) {
    console.error(where, svg.match(/data-mjx-error="(.*?)"/)?.[1], tex);
    process.exitCode = 1;
  }
}
console.log('MathJax checked', cases.length, 'expressions');
