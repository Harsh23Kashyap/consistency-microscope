import fs from 'node:fs';import vm from 'node:vm';import assert from 'node:assert/strict';
let source=fs.readFileSync('ui-src/review.js','utf8').replace("document.addEventListener('DOMContentLoaded',mount);","globalThis.test={scopeRows,summarize,valid,flagged};");
const context={document:{addEventListener(){}},console};vm.createContext(context);vm.runInContext(source,context);
const {scopeRows,summarize,valid,flagged}=context.test,data=JSON.parse(fs.readFileSync('site-v2/evidence.json'));
const c={mae:.08,tolerance:.1,coverage:70};const all=summarize(data.rows,c),get=m=>all.find(r=>r.method===m);
assert.equal(get('dispersion_ridge').within,699);assert.equal(get('uniform_ridge').within,708);assert.equal(get('count_ridge').within,702);assert.equal(get('dispersion_ridge').meets,false);assert.equal(get('uniform_ridge').meets,true);
for(const r of all)assert.ok(Math.abs(r.mae-data.primary.metrics[r.method].prompt_weighted_mae)<1e-12);
for(const cell of new Set(data.rows.map(r=>r.cell))){const rows=scopeRows(data,cell);assert.equal(rows.length%10,0);assert.equal(summarize(rows,c)[0].groups,rows.length/10);}
assert.equal(valid({...c,mae:NaN}),false);assert.equal(valid({...c,coverage:101}),false);assert.equal(valid({...c,tolerance:-1}),false);assert.equal(summarize(data.rows,{mae:0,tolerance:0,coverage:100}).some(r=>r.meets),false);
assert.equal(data.rows.filter(r=>r.assumed_identical_edges>0).length,329);assert.equal(data.rows.filter(r=>r.group==='mistral/109'&&r.prompt_text_conflict).length,10);assert.ok(data.rows.some(flagged));console.log('PASS error-budget logic: all eight rules, whole-cell scopes, invalid gates and input flags.');
