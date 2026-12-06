import fs from 'fs';
import path from 'path';
import { mathjax } from 'mathjax-full/js/mathjax.js';
import { TeX } from 'mathjax-full/js/input/tex.js';
import { SVG } from 'mathjax-full/js/output/svg.js';
import { liteAdaptor } from 'mathjax-full/js/adaptors/liteAdaptor.js';
import { RegisterHTMLHandler } from 'mathjax-full/js/handlers/html.js';
import { AllPackages } from 'mathjax-full/js/input/tex/AllPackages.js';

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const tex = new TeX({
  packages: AllPackages.filter((p) => !['bussproofs'].includes(p)),
  formatError: (_jax, err) => {
    throw err;
  },
});
const doc = mathjax.document('', {
  InputJax: tex,
  OutputJax: new SVG({ fontCache: 'none' }),
});

const files = process.argv.slice(2);
if (files.length === 0) {
  console.error('Usage: node scripts/check_math.mjs <file1.md> [file2.md ...]');
  process.exit(2);
}

let totalFormulas = 0;
let totalDisplay = 0;
let totalErrors = 0;
let totalPipeInTable = 0;
let totalRawDollar = 0;
let totalStrayDollars = 0;
const wideBlocks = [];
const missingLinks = [];

for (const fileArg of files) {
  const absPath = path.resolve(fileArg);
  const baseDir = path.dirname(absPath);
  const md = fs.readFileSync(absPath, 'utf8');
  const lines = md.split('\n');
  const items = [];

  // 1. Collect ```math display fences (including inside blockquotes)
  let inMath = false;
  let inOtherFence = false;
  let buf = [];
  let startLine = 0;
  lines.forEach((line, idx) => {
    const s = line.replace(/^>\s?/, '').trimStart();
    if (!inMath && !inOtherFence && s.startsWith('```math')) {
      inMath = true;
      buf = [];
      startLine = idx + 1;
    } else if (inMath && s.startsWith('```')) {
      inMath = false;
      items.push({ display: true, tex: buf.join('\n'), line: startLine, file: fileArg });
    } else if (inMath) {
      buf.push(s);
    } else if (!inOtherFence && s.startsWith('```')) {
      inOtherFence = true;
    } else if (inOtherFence && s.startsWith('```')) {
      inOtherFence = false;
    }
  });
  if (inMath) {
    totalErrors++;
    console.error(`UNCLOSED math fence in ${fileArg} at line ${startLine}`);
  }

  // 2. Collect inline $`...`$ outside code fences, flag stray $$ and bare $x$
  let inFence = false;
  lines.forEach((line, idx) => {
    const s = line.replace(/^>\s?/, '').trim();
    if (s.startsWith('```')) {
      inFence = !inFence;
      return;
    }
    if (inFence) return;

    if (/(^|[^\\])\$\$/.test(line.replace(/\$`[^`]+`\$/g, '').replace(/`[^`]+`/g, ''))) {
      totalStrayDollars++;
      console.error(`STRAY-$$ ${fileArg}:${idx + 1}: ${line.trim().slice(0, 120)}`);
    }

    for (const m of line.matchAll(/\$`([^`]+)`\$/g)) {
      items.push({ display: false, tex: m[1], line: idx + 1, row: line, file: fileArg });
    }

    const stripped = line
      .replace(/\$`[^`]+`\$/g, '')
      .replace(/`[^`]+`/g, '')
      .replace(/\\\$/g, '');
    if (/\$[^\s$0-9`][^$]*\$/.test(stripped)) {
      totalRawDollar++;
      console.error(`BARE-DOLLAR-MATH in ${fileArg}:${idx + 1}: ${line.trim().slice(0, 120)}`);
    }

    // Check relative markdown links and HTML src/href
    const cleanLine = line.replace(/`[^`]*`/g, '');
    for (const m of cleanLine.matchAll(/\]\(((?!https?:|mailto:|#)[^)\s]+)\)/g)) {
      const target = m[1].split('#')[0];
      if (target && !fs.existsSync(path.resolve(baseDir, target))) {
        missingLinks.push(`${fileArg}:${idx + 1} -> ${m[1]}`);
      }
    }
    for (const m of cleanLine.matchAll(/(?:src|href)="((?!https?:|mailto:|#)[^"\s]+)"/g)) {
      const target = m[1].split('#')[0];
      if (target && !fs.existsSync(path.resolve(baseDir, target))) {
        missingLinks.push(`${fileArg}:${idx + 1} -> ${m[1]}`);
      }
    }
  });

  // 3. Validate extracted formulas via MathJax
  let fileErrs = 0;
  let filePipes = 0;
  let fileWide = [];
  for (const it of items) {
    totalFormulas++;
    if (it.display) totalDisplay++;
    try {
      const node = doc.convert(it.tex, { display: it.display });
      const svg = adaptor.outerHTML(node);
      const w = parseFloat((svg.match(/width="([\d.]+)ex"/) || [])[1] || '0');
      if (it.display && w > 95) {
        wideBlocks.push({ file: path.basename(fileArg), line: it.line, widthEx: w });
        fileWide.push([it.line, w]);
      }
    } catch (err) {
      totalErrors++;
      fileErrs++;
      console.error(`TEX-ERROR ${fileArg}:${it.line}: ${err.message}\n  ${it.tex.slice(0, 140)}`);
    }
    if (!it.display && it.row && it.row.trim().startsWith('|') && it.tex.includes('|')) {
      totalPipeInTable++;
      filePipes++;
      console.error(`PIPE-IN-TABLE ${fileArg}:${it.line}: ${it.tex}`);
    }
  }

  const dispCount = items.filter((i) => i.display).length;
  console.log(
    `${fileArg}: checked ${items.length} formulas (${dispCount} display), errors=${fileErrs}, pipes=${filePipes}, wide(>95ex)=${JSON.stringify(fileWide)}`
  );
}

console.log(
  `TOTAL: ${totalFormulas} formulas (${totalDisplay} display) across ${files.length} files | ` +
    `errors=${totalErrors}, pipe_in_table=${totalPipeInTable}, bare_dollar=${totalRawDollar}, ` +
    `stray_$$=${totalStrayDollars}, wide(>95ex)=${wideBlocks.length}, missing_links=${missingLinks.length}`
);
if (wideBlocks.length > 0) {
  console.log('wide display blocks:', JSON.stringify(wideBlocks));
}
if (missingLinks.length > 0) {
  console.log('missing links:', JSON.stringify(missingLinks, null, 2));
}

if (
  totalErrors ||
  totalPipeInTable ||
  totalRawDollar ||
  totalStrayDollars ||
  wideBlocks.length > 0 ||
  missingLinks.length > 0
) {
  console.error('MATH CHECK FAILED');
  process.exit(1);
}
console.log('MATH CHECK OK');
