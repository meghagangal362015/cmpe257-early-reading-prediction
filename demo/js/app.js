
(function(){
"use strict";
const NS="http://www.w3.org/2000/svg";
const $=id=>document.getElementById(id);
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const el=(tag,a,txt)=>{const e=document.createElementNS(NS,tag);for(const k in a)e.setAttribute(k,a[k]);if(txt!=null)e.textContent=txt;return e};
const f3=v=>v==null?"–":(+v).toFixed(3);
const F=P.features;
const META={
  RMwidRS:["Woodcock Word Identification","items right","r","Reads real words aloud; raw count of items right. Same test is the outcome for the Word ID target."],
  RMwdaRS:["Woodcock Word Attack","items right","r","Sounds out made-up words (decoding); raw count right. Outcome test for the Word Attack target."],
  NWFcls:["DIBELS letter sounds","per minute","r","Nonsense Word Fluency: correct letter sounds per minute."],
  NWFwrc:["DIBELS words recoded","per minute","r","Nonsense Word Fluency: whole nonsense words read correctly."],
  ORFwc:["Oral reading fluency","words / min","r","DIBELS ORF: words read correctly in one minute of connected text."],
  SAwrS:["SAT word reading","scaled score","r","Stanford Achievement Test-10, word reading subtest."],
  SAsrS:["SAT sentence reading","scaled score","r","Stanford Achievement Test-10, sentence reading subtest."],
  SAtoS:["SAT total reading","scaled score","r","Stanford Achievement Test-10 total reading score."],
  Gender:["Gender","coded 0 / 1","s","Student gender, binary coded."],
  Tx:["Reading program","0 = control, 1 = ECRI","s","Whether the student's classroom received the ECRI intervention."],
  Age1b:["Age","months","s","Age in months at the fall testing."],
  Tier2_N:["At-risk readers in class","students","c","Number of Tier 2 (at-risk) students in the classroom."],
  grp_rate:["Group rate","rating","c","Classroom observation measure of small-group instruction."],
  rcmistot:["Classroom management","rating","c","Observed classroom management rating."],
  gnrl_fid:["Intervention fidelity","0 to 1","c","How faithfully the teacher delivered the program."],
  TKPctCrct:["Teacher knowledge","% correct","c","Teacher's score on a reading-knowledge test."]};
const GRPNAME={r:"Reading test",s:"Student",c:"Classroom"};
const TN={RMwidRS:"Word ID",RMwdaRS:"Word Attack","Word Identification":"Word ID","Word Attack":"Word Attack"};

/* ---------- helpers ---------- */
function segBind(id,cb){const g=$(id);g.addEventListener("click",e=>{const b=e.target.closest("button");if(!b||!g.contains(b))return;
  g.querySelectorAll("button").forEach(x=>x.classList.toggle("on",x===b));cb(b.dataset.v??b.dataset.p)})}
// grouped horizontal bars. rows:[{name,vals:[..],color?,key?,hl?}], series:[{name,color}]
function bars(rows,series,o={}){
  const lo=o.min??0,hi=o.max??1,fmt=o.fmt||f3,sym=lo<0;
  const pct=v=>Math.max(0,Math.min(100,(v-lo)/(hi-lo)*100));
  const ref=o.ref!=null?`<span class="ref" style="left:${pct(o.ref)}%"></span>`:"";
  return `<div class="bc">${rows.map(r=>`<div class="row${r.hl?" hl":""}"><div class="nm">${r.dot?`<span class="dot" style="background:${r.dot}"></span>`:""}${r.link?`<a href="${r.link}" style="color:inherit"><span>${r.name}</span></a>`:`<span title="${r.name.replace(/<[^>]*>/g,"")}">${r.name}</span>`}</div>
    <div class="bars">${r.vals.map((v,i)=>{if(v==null)return "";const c=r.colors?.[i]||series[i]?.color||"var(--navy)";
      let bar;
      if(sym){const z=pct(0),p=pct(v);bar=v>=0?`<i style="left:${z}%;width:${p-z}%;background:${c}"></i>`:`<i style="left:${p}%;width:${z-p}%;background:${c}"></i>`}
      else bar=`<i style="width:${pct(v)}%;background:${c}"></i>`;
      return `<div class="b" title="${series[i]?.name||""}"><div class="t">${bar}${sym?`<span class="ref" style="left:${pct(0)}%;opacity:.3"></span>`:ref}</div><span class="v">${fmt(v)}</span></div>`}).join("")}</div></div>`).join("")}
    ${o.axis!==false?`<div class="row"><span></span><div class="axisnote"><span>${o.minLabel??lo}</span><span>${o.maxLabel??hi}</span></div></div>`:""}</div>`;
}
const legend=series=>series.map(s=>`<span><i style="background:${s.color}"></i>${s.name}</span>`).join("");
function table(head,rows,hl){return `<div class="scroll"><table class="mt"><thead><tr>${head.map(h=>`<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map((r,i)=>`<tr${hl&&hl(r,i)?' class="hl"':""}>${r.map(c=>`<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`}
// line chart into svg. series:[{name,color,pts:[[x,y]]}], xs: tick positions [{x,label}]
function lines(svg,series,o){
  svg.textContent="";const W=o.W||640,H=o.H||260,L=52,R=16,Tp=14,B=38;svg.setAttribute("viewBox",`0 0 ${W} ${H}`);
  const xs=o.xs,x0=o.xmin??Math.min(...xs.map(t=>t.x)),x1=o.xmax??Math.max(...xs.map(t=>t.x));
  const ty=o.log?v=>Math.log10(Math.max(v,o.ymin)):v=>v,y0=ty(o.ymin),y1=ty(o.ymax);
  const X=x=>L+(x-x0)/(x1-x0||1)*(W-L-R),Y=v=>Tp+(y1-ty(v))/(y1-y0)*(H-Tp-B);
  const mut=css("--muted"),line=css("--line");
  if(o.shade)o.shade.forEach(x=>svg.appendChild(el("rect",{x:X(x-.5),y:Tp,width:X(1)-X(0),height:H-Tp-B,fill:css("--lowbg")})));
  (o.yt||[]).forEach(v=>{svg.appendChild(el("line",{x1:L,x2:W-R,y1:Y(v),y2:Y(v),stroke:line}));
    svg.appendChild(el("text",{x:L-8,y:Y(v)+4,"text-anchor":"end","font-size":11,fill:mut,"font-family":"IBM Plex Mono,monospace"},o.yfmt?o.yfmt(v):v))});
  xs.forEach(t=>svg.appendChild(el("text",{x:X(t.x),y:H-B+18,"text-anchor":"middle","font-size":11,fill:mut,"font-family":"IBM Plex Mono,monospace"},t.label)));
  if(o.xlabel)svg.appendChild(el("text",{x:(L+W)/2,y:H-4,"text-anchor":"middle","font-size":12,fill:mut},o.xlabel));
  if(o.vx!=null&&o.vx>=0)svg.appendChild(el("line",{x1:X(o.vx),x2:X(o.vx),y1:Tp,y2:H-B,stroke:css("--ink"),"stroke-dasharray":"4 3"}));
  if(o.ref!=null){svg.appendChild(el("line",{x1:L,x2:W-R,y1:Y(o.ref),y2:Y(o.ref),stroke:mut,"stroke-dasharray":"5 4"}));
    if(o.refLabel)svg.appendChild(el("text",{x:W-R,y:Y(o.ref)-5,"text-anchor":"end","font-size":11,fill:mut},o.refLabel))}
  series.forEach(s=>{const c=s.color.startsWith("--")?css(s.color):s.color;
    svg.appendChild(el("polyline",{points:s.pts.map(p=>X(p[0])+","+Y(p[1])).join(" "),fill:"none",stroke:c,"stroke-width":s.w||2.4,"stroke-dasharray":s.dash||"none"}));
    if(!s.nodots)s.pts.forEach(p=>svg.appendChild(el("circle",{cx:X(p[0]),cy:Y(p[1]),r:3.5,fill:c})))});
  if(o.pt)svg.appendChild(el("circle",{cx:X(o.pt[0]),cy:Y(o.pt[1]),r:6.5,fill:css("--c0"),stroke:css("--surface"),"stroke-width":2}));
}
const C=v=>`var(${v})`;

/* ---------- team & model registry ---------- */
const TEAM={Anupama:{name:"Anupama Singh",c:"--a1",role:"Baseline models: Logistic & Linear Regression, Decision Tree and Tree Regressor. Extensions: Lasso, Ridge, SVM tuning, tree-depth study, collinearity check and t-SNE."},
  Megha:{name:"Megha Gangal",c:"--a2",role:"Random Forest and XGBoost, Gaussian Naive Bayes, hyperparameter tuning, feature-group ablation and feature importance."},
  Supriya:{name:"Supriya Kavitha Venkatesan",c:"--a3",role:"MLP (Zeros, Mean, Indicator) and MaskMLP reimplementation with self-supervised pretraining, paper Table 1 comparison, embedding-collapse checks, kNN and robustness extensions."}};
const B=(m,t,s="school")=>D.baseline[`${s}|${t}|${m}`];
const two=(a,b)=>({wid:a,wda:b});
const MET={
  lr:two(B("Logistic Regression","Word Identification"),B("Logistic Regression","Word Attack")),
  linr:two(B("Linear Regression","Word Identification"),B("Linear Regression","Word Attack")),
  dt:two(B("Decision Tree","Word Identification"),B("Decision Tree","Word Attack")),
  dtr:two(B("Decision Tree Regressor","Word Identification"),B("Decision Tree Regressor","Word Attack")),
  lasso:two(B("Lasso Logistic Regression","Word Identification"),B("Lasso Logistic Regression","Word Attack")),
  ridge:two(B("Ridge Logistic Regression","Word Identification"),B("Ridge Logistic Regression","Word Attack")),
  svm:two(B("SVM","Word Identification"),B("SVM","Word Attack")),
  rf:two({acc:.6375,accsd:.0614,pr:.692},{acc:.5863,accsd:.0551,pr:.6686}),
  xgb:two({acc:.6177,accsd:.0385,pr:.6835},{acc:.6146,accsd:.0699,pr:.6786}),
  nb:two({acc:.6274,accsd:.04,pr:.6434},{acc:.5933,accsd:.0602,pr:.666}),
  trf:two({acc:.6347,accsd:.0533,pr:.6935},{acc:.5848,accsd:.0573,pr:.6777}),
  txgb:two({acc:.6558,accsd:.0554,pr:.7118},{acc:.6118,accsd:.055,pr:.6863}),
  mlpz:two({acc:.5988,accsd:.0724,pr:.6454},{acc:.5872,accsd:.0687,pr:.6564}),
  mlpi:two({acc:.5629,accsd:.0728,pr:.6023},{acc:.5694,accsd:.088,pr:.6461}),
  mask:two({acc:.5646,accsd:.0648,pr:.6096},{acc:.5924,accsd:.0694,pr:.646}),
  knn:two({acc:.5879,accsd:.0392,pr:.6025},{acc:.5501,accsd:.0441,pr:.6227})};
function metTiles(m,extra=""){return "";
  const row=(k,lab)=>{const a=m.wid[k],b=m.wda[k];if(a==null&&b==null)return "";return `<tr><td>${lab}</td><td>${f3(a)}${k==="acc"&&m.wid.accsd?` <span style="color:var(--muted)">± ${f3(m.wid.accsd)}</span>`:""}</td><td>${f3(b)}${k==="acc"&&m.wda.accsd?` <span style="color:var(--muted)">± ${f3(m.wda.accsd)}</span>`:""}</td></tr>`};
  const num=(k,lab,d=2)=>m.wid[k]!=null?`<tr><td>${lab}</td><td>${(+m.wid[k]).toFixed(d)}</td><td>${(+m.wda[k]).toFixed(d)}</td></tr>`:"";
  return `<div class="panel"><h3>Results <small>school-grouped 5-fold CV, mean (± SD across folds)</small></h3>
    <div class="scroll"><table class="mt"><thead><tr><th>Metric</th><th>Word ID</th><th>Word Attack</th></tr></thead><tbody>
    ${row("acc","Accuracy")}${row("pr","PR-AUC")}${row("roc","ROC AUC")}${row("prec","Precision")}${row("rec","Recall")}${num("mae","MAE (points of gain)")}${num("rmse","RMSE (points of gain)")}
    </tbody></table></div>${extra}</div>`}
function about(how,settings){return "";return `<div class="panel"><h3>How it works</h3><p>${how}</p>${settings?`<dl class="kv">${settings.map(([k,v])=>`<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`:""}</div>`}
function head(m){return "";const t=TEAM[m.owner];return `<div class="mhead"><span class="tag"><span class="dot" style="background:${C(t.c)}"></span>${t.name} · ${m.fam}</span><h3>${m.name}</h3>${m.blurb?`<p class="lead" style="margin:0">${m.blurb}</p>`:""}</div>`}

/* ---------- model-specific renderers ---------- */
function coefPanel(kind){
  const tabs=`<div class="seg" id="coef-t"><button data-v="RMwidRS" class="on">Word ID</button><button data-v="RMwdaRS">Word Attack</button></div>`;
  return {html:`<div class="panel"><div class="panel-h"><h3>${kind==="logit"?"Coefficients (log-odds per 1 SD)":"Coefficients (points of gain per 1 SD)"}</h3>${tabs}</div><div id="coef-body"></div>
    <p class="note">Fitted on all 706 students after standard scaling, so the bars compare directly. Positive = pushes toward higher growth.</p></div>`,
    after(){const draw=t=>{const m=P.models[t],c=kind==="logit"?m.logit_coef:m.lin_coef;
      const rows=F.map((f,i)=>({name:`${META[f][0]} <span class="mono" style="color:var(--muted);font-size:11px">${f}</span>`,v:c[i]})).sort((a,b)=>Math.abs(b.v)-Math.abs(a.v));
      const mx=Math.max(...rows.map(r=>Math.abs(r.v)))*1.05;
      $("coef-body").innerHTML=bars(rows.map(r=>({name:r.name,vals:[r.v],colors:[r.v>=0?C("--good"):C("--low")]})),[{name:"coef"}],{min:-mx,max:mx,fmt:v=>(v>=0?"+":"")+v.toFixed(2),minLabel:"lower growth",maxLabel:"higher growth"})};
      segBind("coef-t",draw);draw("RMwidRS")}}
}
const MODELS={
 lr:{name:"Logistic Regression",owner:"Anupama",fam:"Linear classifier",sec:"paper",met:"lr",
   blurb:"The paper's main traditional baseline. Try it live below: change a child's fall values and watch the prediction.",
   render(){const cp=coefPanel("logit");return {html:head(this)+screenerPanel()+metTiles(MET.lr)+about(
     "Weights each of the 16 scaled features, adds them up, and squashes the sum through a sigmoid into a probability of high growth. Probability ≥ 0.5 means high growth. Weights are learned by L-BFGS, which minimizes log-loss in about a dozen iterations; there are no epochs.",
     [["Pipeline","StandardScaler → LogisticRegression"],["Settings","L2 penalty, C = 1, solver lbfgs, max_iter 2000"],["Paper Table 1","accuracy 0.612 Word ID, 0.592 Word Attack (school split)"]])+cp.html+labPanel(),
     after(){scrMount("lr");cp.after();tuneLab("lr",{penalty:"l2",C:1})}}}},
 linr:{name:"Linear Regression",owner:"Anupama",fam:"Linear regressor",sec:"paper",met:"linr",
   blurb:"Predicts the actual gain in points, then turns it into a label by comparing with the control-group bar.",
   render(){const cp=coefPanel("lin");return {html:head(this)+screenerPanel()+metTiles(MET.linr)+about(
     "Fits a straight-line formula from the 16 features to the spring-minus-fall gain, solved in closed form with the normal equations (no gradient descent). A student is labelled high growth if the predicted gain beats the training folds' control-group average.",
     [["Pipeline","StandardScaler → LinearRegression"],["Target","gain = spring − fall raw score (mean 27.8 Word ID, 12.2 Word Attack)"],["Label rule","predicted gain > control average (26.3 / 10.8)"]])+cp.html,after(){cp.after();scrMount("linr")}}}},
 dt:{name:"Decision Tree",owner:"Anupama",fam:"Tree classifier",sec:"paper",met:"dt",
   blurb:"Asks yes/no questions about the features. Move the depth slider to see when it starts to overfit.",
   render(){return {html:head(this)+screenerPanel()+`<div class="panel"><h3>Explore depth and overfitting</h3><div id="mount-dt"></div></div>`+metTiles(MET.dt)+about(
     "Splits students by the single question that best separates high from low growth (Gini impurity), then repeats inside each branch. The reported model picks the depth from 2 to 8 inside the training folds, with at least 20 students per leaf.",
     [["Settings","max_depth tuned 2–8 (inner 4-fold), min_samples_leaf 20"],["First split","fall Word ID score ≤ 20.5"]]),after(){mount("w-dt","mount-dt");dtDraw();scrMount("dt")}}}},
 dtr:{name:"Decision Tree Regressor",owner:"Anupama",fam:"Tree regressor",sec:"paper",met:"dtr",
   blurb:"Same tree idea, but each leaf predicts an average gain instead of a class.",
   render(){return {html:head(this)+metTiles(MET.dtr)+about(
     "Each leaf outputs the mean gain of its training students, so predictions come in a few flat bands. That makes it bad at very high or very low gains, but its label (predicted gain vs the control bar) is as accurate as the classifier tree.",
     [["Settings","max_depth tuned 2–8, min_samples_leaf 20"],["Label rule","predicted gain > control average"]])}}},
 rf:{name:"Random Forest",owner:"Megha",fam:"Tree ensemble",sec:"paper",met:"rf",
   blurb:"Hundreds of trees on random subsets of students and features, voting together.",
   render(){return {html:head(this)+screenerPanel()+metTiles(MET.rf)+about(
     "Each tree sees a bootstrap sample of students and a random subset of features at every split; averaging many decorrelated trees cuts the variance of a single tree.",
     [["Evaluation","5-fold GroupKFold by school, 706 students"],["Tuned version","see Extended models → RF & XGBoost tuning"]])+impPanel("rf")+labPanel(),after(){impAfter();tuneLab("rf",TLDEF.rf);scrMount("rf")}}}},
 xgb:{name:"XGBoost",owner:"Megha",fam:"Gradient-boosted trees",sec:"paper",met:"xgb",
   blurb:"Builds small trees one after another, each fixing the errors of the ones before.",
   render(){return {html:head(this)+screenerPanel()+metTiles(MET.xgb)+about(
     "Gradient boosting: every new shallow tree is fitted to the remaining errors of the ensemble, with a learning rate shrinking each step. In the paper's Table 1 it is the second traditional model next to Logistic Regression.",
     [["Paper Table 1","accuracy 0.650 Word ID, 0.609 Word Attack (school split)"],["Tuned version","learning rate, depth and number of trees: see Extended models"]])+impPanel("loo")+labPanel(),after(){impAfter();tuneLab("xgb",TLDEF.xgb);scrMount("xgb")}}}},
 mlp:{name:"MLP (Zeros, Mean, Indicator)",owner:"Supriya",fam:"Neural network",sec:"paper",met:"mlpz",
   blurb:"Three-layer, 64-unit network with the paper's three ways of handling missing values.",
   render(){return {html:head(this)+screenerPanel()+nnTable(["MLP_zero","MLP_mean","MLP_indicator"])+about(
     "A feed-forward network (3 layers × 64 units) trained with binary cross-entropy. The variants differ only in how missing features are filled: <b>Zeros</b> encodes them as −1, <b>Mean</b> fills the training mean, <b>Indicator</b> adds a 0/1 missing flag per feature.",
     [["Training","Adam, lr 1e-3, batch 64, ≤ 100 epochs, early stopping on a grouped 20% validation split (patience 15)"],["Inputs","min-max scaled, missing = −1"],["Rows","936 per target (paper rule) and 706 (complete)"]])+diagPanel(),after(){diagDraw();scrMount("mlp")}}}},
 mask:{name:"MaskMLP",owner:"Supriya",fam:"Self-supervised neural network",sec:"paper",met:"mask",
   blurb:"The paper's proposed model: pretrain on all 6,916 students by masking features, then fine-tune on the labelled ones.",
   render(){return {html:head(this)+nnTable(["MaskMLP"])+rankPanel()+extraPanel()+about(
     "Pretraining hides exactly 25% of each student's observed features and teaches the encoder to map the masked and full versions to similar embeddings (cosine loss). The pretrained encoder is then fine-tuned with labels. Pretraining needs no labels, so it uses all 6,916 students.",
     [["Masking","hide 25% of each student's observed values (set to −1)"],["Pretraining","cosine embedding loss, ≤ 100 epochs"],["Fine-tuning","BCE, same settings as the MLPs"]]),after(){}}}},
 lasso:{name:"Lasso (L1) Logistic Regression",owner:"Anupama",fam:"Regularized linear",sec:"ext",met:"lasso",
   blurb:"Logistic Regression with an L1 penalty that can switch features off entirely.",
   render(){return {html:head(this)+metTiles(MET.lasso)+about("Adds the sum of absolute weights to the loss. Small C means a strong penalty and pushes weak features to exactly zero, giving a sparser model. C is chosen inside the training folds.",
     [["Settings","penalty l1, solver liblinear/saga, C tuned in inner 4-fold CV"],["Result","no gain over plain Logistic Regression: the 16 features carry little redundant noise"]])+labPanel(),after(){tuneLab("lr",{penalty:"l1",C:0.1})}}}},
 ridge:{name:"Ridge (L2) Logistic Regression",owner:"Anupama",fam:"Regularized linear",sec:"ext",met:"ridge",
   blurb:"Logistic Regression with a tuned L2 penalty that shrinks all weights.",
   render(){return {html:head(this)+metTiles(MET.ridge)+about("Adds the sum of squared weights to the loss, shrinking every weight toward zero without removing any. C is tuned inside the training folds.",
     [["Settings","penalty l2, C tuned in inner 4-fold CV"],["Result","matches plain Logistic Regression (which already uses C = 1)"]])+labPanel(),after(){tuneLab("lr",{penalty:"l2",C:1})}}}},
 svm:{name:"SVM (tuned)",owner:"Anupama",fam:"Kernel classifier",sec:"ext",met:"svm",
   blurb:"Support Vector Machine with linear and RBF kernels; how much tuning helps.",
   render(){return {html:head(this)+metTiles(MET.svm)+about("Finds the boundary with the widest margin between classes. The RBF kernel lets the boundary curve. The kernel, C and gamma are chosen inside the training folds by ROC AUC.",
     [["Grid used (24)","linear C ∈ {0.01, 0.03, 0.1, 0.3, 1, 3}; RBF C ∈ {0.1 … 30} × gamma ∈ {scale, 0.01, 0.03}"],["Why 24","more settings (48, 102, 150 random) overfit the inner folds and score lower on new schools"]])+marginPanel()+`<div style="display:grid;gap:16px"><div class="panel" style="padding:12px 16px"><div class="panel-h"><h3>Tune it yourself</h3><div class="seg" id="tw"><button data-v="one" class="on">Kernel, C and gamma</button><button data-v="grid">Grid search size</button></div></div></div>${labPanel()}${svmPanel()}</div>`,after(){marginAfter();tuneLab("svm",{kernel:"rbf",C:1,gamma:0.01});svmAfter()}}}},
 dtdepth:{name:"Tree depth & overfitting",owner:"Anupama",fam:"Analysis",sec:"ext",
   blurb:"When does a decision tree start memorizing the training schools?",
   render(){return {html:head(this)+`<div class="panel"><div id="mount-dt"></div></div>`+`<div class="panel"><h3>Takeaway</h3><ul class="pts">
     <li>With no leaf limit, overfitting starts at <b>depth 5</b>; at depth 20 the tree is 100% right on training students but 56.5% on new schools.</li>
     <li>A minimum of 20 students per leaf stops the growth at about depth 8, so deeper limits change nothing.</li>
     <li>Tuning over depths up to 20 picks the same shallow trees as 2–8.</li></ul></div>`,after(){mount("w-dt","mount-dt");dtDraw()}}}},
 nb:{name:"Gaussian Naive Bayes",owner:"Megha",fam:"Probabilistic classifier",sec:"ext",met:"nb",
   blurb:"Assumes every feature is independent given the class.",
   render(){return {html:head(this)+metTiles(MET.nb)+about("Models each feature as a normal distribution within each class and multiplies the 16 likelihoods. The independence assumption is broken here: the reading tests correlate up to 0.75, so the model double-counts the same evidence.",
     [["Result","below Random Forest and XGBoost for Word ID; close to Random Forest for Word Attack"]])}}},
 tune:{name:"RF & XGBoost tuning",owner:"Megha",fam:"Hyperparameter search",sec:"ext",met:"txgb",
   blurb:"Grid search over tree count, depth, leaf size and learning rate.",
   render(){return {html:head(this)+screenerPanel()+labPanel(true)+tunePanel(),after(){tuneAfter();tuneLab("xgb",TLDEF.xgb,true);scrMount("xgb")}}}},
 fga:{name:"Feature-group ablation",owner:"Megha",fam:"Analysis",sec:"ext",
   blurb:"Remove one group of features at a time and see how much the tuned models lose.",
   render(){return {html:head(this)+fgaPanel(),after:fgaAfter}}},
 knn:{name:"k-Nearest Neighbours",owner:"Supriya",fam:"Instance-based",sec:"ext",met:"knn",
   blurb:"Label a student by the majority of the k most similar students, on raw features or on MaskMLP embeddings.",
   render(){return {html:head(this)+knnPanel()+about("kNN_raw uses the 16 scaled features with Euclidean distance. kNN_MaskMLP_embedding uses the pretrained encoder's output with cosine distance, to test what the pretraining keeps. k (3 to 101) is chosen on a grouped validation split in each fold.",
     [["Rows","936 per target, seed 42, same folds as the neural runs"],["Finding","embeddings are at chance (balanced accuracy 0.50): the collapsed encoder no longer tells students apart"]])+labPanel(),after(){knnAfter();tuneLab("knn",{n_neighbors:31,weights:"uniform"})}}}},
 robust:{name:"Robustness: missing data & few labels",owner:"Supriya",fam:"Stress test",sec:"ext",
   blurb:"MaskMLP is designed for incomplete records and unlabeled students, so test it exactly there.",
   render(){return {html:head(this)+robustPanel(),after:robustAfter}}}
};
const PAPER=[["all",["lr","svm","xgb","mask"]]];
const EXT=[["Anupama",["lasso","ridge","svm","dtdepth"]],["Megha",["nb","tune","fga"]],["Supriya",["knn","robust"]]];

/* ---------- extra panels ---------- */
function nnTable(models){
  const rows=[],t1=D.table1.filter(r=>r.split==="school");
  const names={MLP_zero:"MLP (Zeros)",MLP_mean:"MLP (Mean)",MLP_indicator:"MLP (Indicator)",MaskMLP:"MaskMLP",LogisticRegression:"Logistic Regression (ref.)",XGBoost:"XGBoost (ref.)"};
  [...models,"LogisticRegression","XGBoost"].forEach(m=>{const a=t1.find(r=>r.model===m&&r.target==="RMwidRS_target"),b=t1.find(r=>r.model===m&&r.target==="RMwdaRS_target");
    rows.push([names[m],f3(a.pa),f3(a.oa),f3(b.pa),f3(b.oa)])});
  const c706={MLP_zero:MET.mlpz,MLP_mean:MET.mlpz,MLP_indicator:MET.mlpi,MaskMLP:MET.mask};
  const r2=models.map(m=>[names[m],f3(c706[m].wid.acc),f3(c706[m].wid.pr),f3(c706[m].wda.acc),f3(c706[m].wda.pr)]);
  r2.push(["Logistic Regression (ref.)","0.638","0.691","0.601","0.675"],["XGBoost (ref.)","0.622","0.674","0.606","0.674"]);
  return `<div class="panel"><h3>Accuracy: paper vs ours <small>school split, 936 students, 5 seeds × 5 folds</small></h3>
    ${table(["Model","Paper Word ID","Ours Word ID","Paper Word Attack","Ours Word Attack"],rows,(r,i)=>i<models.length)}
    <h3 style="margin-top:6px">On the 706 complete students <small>3 seeds × 5 folds</small></h3>
    ${table(["Model","Word ID acc.","Word ID PR-AUC","Word Attack acc.","Word Attack PR-AUC"],r2,(r,i)=>i<models.length)}
    <p class="note">With no missing values, Zeros and Mean are identical, as expected. Choosing each network's epoch on the test fold (a diagnostic that uses test labels) closes most of the gap to the paper, so checkpoint selection is the likely difference.</p></div>`}
function collapsePanel(){return `<div class="panel"><h3>Embedding collapse during pretraining</h3>
  <svg id="col-chart" class="lc" role="img" aria-label="Embedding spread by epoch"></svg>
  <p class="note">Average spread of the 6,916 embeddings per epoch (school split, Word ID, 5 folds; log scale). It falls from 0.038 to about 0.000005: every student ends up with almost the same embedding. This happened in all ${D.collapse.collapsed} of ${D.collapse.cosine_runs} cosine runs.</p></div>`}
function collapseDraw(){const p=D.pretrain;const pts=[[0,p.before],...p.epoch.map((e,i)=>[e,p.spread[i]])];
  lines($("col-chart"),[{name:"spread",color:"--a3",pts,nodots:true}],{W:640,H:240,xs:[0,20,40,60,80,100].map(x=>({x,label:x})),xmin:0,xmax:100,ymin:1e-6,ymax:0.1,log:true,yt:[1e-6,1e-5,1e-4,1e-3,1e-2,1e-1],yfmt:v=>v.toExponential(0),xlabel:"pretraining epoch",ref:0.0038,refLabel:"collapse warning (10% of start)"})}
function lossPanel(){return `<div class="panel"><h3>Pretraining loss ablation <small>paper Table 4, school split, Word ID</small></h3><div id="loss-body"></div>
  <p class="note">Balanced accuracy of MaskMLP with each pretraining loss. Orange = the embeddings collapsed (spread below 0.0038). Collapse-resistant losses avoid it but do not make MaskMLP better.</p></div>`}
function lossDraw(){const r=D.ablation_loss.slice().sort((a,b)=>b.ba-a.ba);
  $("loss-body").innerHTML=bars(r.map(x=>({name:x.loss,vals:[x.ba],colors:[x.spread<0.0038?C("--c0"):C("--a3")]})),[{name:"balanced accuracy"}],{min:.5,max:.62,ref:.5})}
function impPanel(kind){return `<div class="panel"><div class="panel-h"><h3>${kind==="rf"?"Permutation importance":"Leave-one-feature-out importance"}</h3>
  <div class="seg" id="imp-t"><button data-v="RMwidRS" class="on">Word ID</button><button data-v="RMwdaRS">Word Attack</button></div></div><div id="imp-body" data-k="${kind}"></div>
  <p class="note">${kind==="rf"?"Drop in score when one feature's values are shuffled, mean over folds (Megha).":"Drop in balanced accuracy when the feature is removed and the model retrained (school split, Supriya's run)."} Bigger = the model relies on it more.</p></div>`}
function impAfter(){const box=$("imp-body"),k=box.dataset.k;const draw=t=>{let rows;
  if(k==="rf")rows=D.rfimp.filter(r=>TN[r.t]===TN[t]).map(r=>({f:r.f,v:r.v}));
  else rows=D.loo.filter(r=>r.t===t&&r.m==="XGBoost").map(r=>({f:r.f,v:r.d}));
  rows.sort((a,b)=>b.v-a.v);const mx=Math.max(...rows.map(r=>Math.abs(r.v)))*1.1;
  box.innerHTML=bars(rows.map(r=>({name:`${META[r.f][0]} <span class="mono" style="color:var(--muted);font-size:11px">${r.f}</span>`,vals:[r.v],colors:[r.v>=0?C("--navy"):C("--p")]})),[{name:"importance"}],{min:-mx,max:mx,fmt:v=>(v>=0?"+":"")+v.toFixed(3),minLabel:"hurts",maxLabel:"helps"})};
  segBind("imp-t",draw);draw("RMwidRS")}
function marginPanel(){return `<div class="panel"><h3>How an SVM draws the line <small>2 features shown; the real model uses 16</small></h3>
  <p style="margin:0;color:var(--muted)">Each dot is a student. The SVM builds the <b>widest road</b> it can between the two groups. The solid line is the boundary; the grey band is the margin.</p>
  <svg id="mg-svg" class="lc" viewBox="0 0 680 430" role="img" aria-label="SVM margin drawn as a road between two groups of students" style="background:var(--bg);border-radius:8px;max-width:440px">
    <polygon id="mg-road" style="fill:var(--track)"/>
    <line id="mg-m1" style="stroke:var(--muted)" stroke-width="1.4" stroke-dasharray="6 5"/><line id="mg-m2" style="stroke:var(--muted)" stroke-width="1.4" stroke-dasharray="6 5"/>
    <line id="mg-bd" style="stroke:var(--ink)" stroke-width="2.5" stroke-linecap="round"/><g id="mg-pts"></g>
    <text x="70" y="40" style="fill:var(--ink);font-size:15px;font-weight:600">Low growth side</text>
    <text x="610" y="410" text-anchor="end" style="fill:var(--ink);font-size:15px;font-weight:600">High growth side</text></svg>
  <div class="legend"><span><i style="background:var(--c0);border-radius:50%"></i>Low growth student</span><span><i style="background:var(--c1);border-radius:50%"></i>High growth student</span>
    <span><i style="background:none;border:2px solid var(--ink);border-radius:50%"></i>Support vector (touches the road)</span><span><i style="background:none;border:2px dashed var(--low);border-radius:50%"></i>Mistake (wrong side)</span></div>
  <div class="ctl wide" style="max-width:680px"><label class="lbl" for="mg-c">C (how strict) <b class="mono" id="mg-cv" style="font-size:16px;color:var(--ink);margin-left:4px"></b></label>
    <input type="range" id="mg-c" min="0" max="100" value="40"><div class="hint2"><span>small C: relaxed, wide road</span><span>big C: strict, narrow road</span></div></div>
  <div class="tiles sm" id="mg-tiles"></div><div class="status" id="mg-msg"></div></div>`}
function marginAfter(){if(!$("mg-svg"))return;
  const A=[60,370],B=[540,50],L=Math.hypot(B[0]-A[0],B[1]-A[1]),n=[(A[1]-B[1])/L,(B[0]-A[0])/L];
  const P=[[95,95,0],[160,70,0],[130,190,0],[210,130,0],[260,85,0],[100,270,0],[175,235,0],[235,190,0],[300,120,0],[80,350,0],[200,300,1],
    [480,330,1],[560,250,1],[600,360,1],[420,380,1],[520,170,1],[380,300,1],[330,330,1],[450,240,1],[290,260,1],[610,150,1],[250,330,0]];
  const s=p=>(p[0]-A[0])*n[0]+(p[1]-A[1])*n[1];
  function draw(){const c=+$("mg-c").value,m=70-c*0.55,Cv=[0.01,0.03,0.1,0.3,1,3,10,30,100][Math.min(8,Math.floor(c/11.2))];
    const o=(p,k)=>[p[0]+n[0]*k,p[1]+n[1]*k],a1=o(A,m),b1=o(B,m),a2=o(A,-m),b2=o(B,-m);
    $("mg-road").setAttribute("points",[a1,b1,b2,a2].map(p=>p.join(",")).join(" "));
    const set=(id,p,q)=>{const e=$(id);e.setAttribute("x1",p[0]);e.setAttribute("y1",p[1]);e.setAttribute("x2",q[0]);e.setAttribute("y2",q[1])};
    set("mg-m1",a1,b1);set("mg-m2",a2,b2);set("mg-bd",A,B);$("mg-cv").textContent="≈ "+Cv;
    let sv=0,bad=0,h="";
    for(const p of P){const d=s(p),wrong=(d>0?1:0)!==p[2],inR=Math.abs(d)<=m+6;if(wrong)bad++;else if(inR)sv++;
      h+=`<circle cx="${p[0]}" cy="${p[1]}" r="8" style="fill:var(${p[2]?"--c1":"--c0"})"/>`;
      if(wrong)h+=`<circle cx="${p[0]}" cy="${p[1]}" r="14" fill="none" style="stroke:var(--low)" stroke-width="2" stroke-dasharray="4 3"/>`;
      else if(inR)h+=`<circle cx="${p[0]}" cy="${p[1]}" r="14" fill="none" style="stroke:var(--ink)" stroke-width="1.6"/>`}
    $("mg-pts").innerHTML=h;
    $("mg-tiles").innerHTML=[["Road width",Math.round(2*m)+" px"],["Support vectors",sv],["Mistakes",bad]].map(([k,v])=>`<div class="tile"><span class="k">${k}</span><span class="v">${v}</span></div>`).join("");
    const [cls,hd,msg]=c<35?["ok","Relaxed","A wide road. It accepts a few students on the wrong side, but the boundary stays simple, so it usually works well on new schools."]
      :c>70?["bad","Strict","A narrow road squeezed between the closest students. It tries not to make any mistakes, which can mean memorizing the training students (overfitting)."]
      :["warn","Balanced","Somewhere in between: this is the trade-off grid search looks for. For Word ID it picked C = 3 with a gently curved (RBF) road."];
    $("mg-msg").className="status "+cls;$("mg-msg").innerHTML=`<span class="s">${hd}</span><p>${msg} Only the circled students (support vectors) decide where the road goes.</p>`}
  $("mg-c").addEventListener("input",draw);draw()}

function svmPanel(){return `<div class="panel" id="gs"><div class="panel-h"><h3>Grid search size <small>how many SVM settings the search tries</small></h3>
  <div class="seg" id="gs-t"><button data-v="RMwidRS" class="on">Word ID</button><button data-v="RMwdaRS">Word Attack</button></div></div>
  <div class="ctl wide" style="max-width:680px"><label class="lbl" for="gs-n">Settings searched <b class="mono" id="gs-nv" style="font-size:16px;color:var(--ink);margin-left:4px"></b></label>
    <input type="range" id="gs-n" min="0" max="7" step="1" value="4"><div class="hint2"><span>2</span><span>4</span><span>7</span><span>9</span><span>24 ✓</span><span>48</span><span>102</span><span>150</span></div></div>
  <div class="health"><div class="status" id="gs-status"></div><div class="tiles sm" id="gs-tiles"></div></div>
  <div class="panel" style="padding:12px 14px;background:var(--bg)"><div class="panel-h"><h3 style="font-size:17px">What the search sees vs what really happens</h3>
    <span class="legend"><span><i style="background:var(--navy);height:4px"></i>Best score inside the training schools</span><span><i style="background:var(--gold);height:4px"></i>Score on unseen schools</span><span><i style="background:var(--lowbg)"></i>Search overfits</span></span></div>
    <div class="scroll"><svg id="gs-chart" class="lc" style="min-width:420px;max-width:560px" role="img" aria-label="Inner vs test ROC AUC by grid size"></svg></div>
    <p class="note">ROC AUC, mean of the 5 school folds. The blue line is the best setting's score in the inner 4-fold CV, which the search uses to pick. More settings always push it up, because with more tries one gets lucky on those folds. The gold line is the honest score on schools the search never saw.</p></div>
  <div id="gs-picks"></div>
  <details><summary style="cursor:pointer;color:var(--navy)">Table of all 10 search setups</summary><div id="svm-body" style="margin-top:8px"></div></details></div>`}
const GS={L:["A","B","C","D","E","F","G","H"],N:[2,4,7,9,24,48,102,150],
  D:{A:"2 settings: linear C=0.1, RBF C=1",B:"4 settings: linear and RBF, 2 values of C each",C:"7 settings: the original grid, gamma left at default",D:"9 settings: RBF only, 3 C × 3 gamma",
     E:"24 settings: linear × 6 C, RBF × 6 C × 3 gamma",F:"48 settings: the 24 plus class weights",G:"102 settings: 4 kernels, wide C and gamma, class weights",H:"150 random settings: 4 kernels, C to 100, 3 scalers"}};
function svmAfter(){
  const st={t:"RMwidRS",i:4},TN2={RMwidRS:"Word Identification",RMwdaRS:"Word Attack"};
  const row=(t,l)=>D.svmtune.find(x=>x.split==="school"&&x.target===TN2[t]&&x.variant.startsWith(l+"."));
  function draw(){const t=st.t,L=GS.L,i=st.i,te=L.map(l=>row(t,l)["ROC AUC"]),inn=L.map(l=>SVMIN[t][l]),best=te.indexOf(Math.max(...te.slice(0,6)));
    const r=row(t,L[i]),gap=inn[i]-te[i],drop=Math.max(...te)-te[i];
    $("gs-nv").textContent=GS.N[i];
    const over=j=>j>4&&inn[j]>=inn[4]&&te[j]<te[4]-0.005;
    let cls,h,msg;
    if(over(i)){cls="bad";h="Search overfits";msg=`Searching ${GS.N[i]} settings looks ${(inn[i]-inn[4]>=0?"+":"")+(inn[i]-inn[4]).toFixed(3)} better inside the training schools than 24, but scores ${(te[4]-te[i]).toFixed(3)} worse on unseen schools.`}
    else if(i>4){cls="warn";h="No gain over 24";msg=`${GS.N[i]} settings cost ${(GS.N[i]/24).toFixed(1)}× the training time of 24 but score the same on unseen schools (${te[i].toFixed(3)} vs ${te[4].toFixed(3)}). The inner score ${inn[i]>inn[4]+0.001?"creeps up ("+inn[4].toFixed(3)+" → "+inn[i].toFixed(3)+"), the first sign of fitting the tuning folds":"does not move"}.`}
    else if(i<3){cls="warn";h="Search too small";msg="Only C changes and gamma stays at its default, so the good smooth RBF boundaries are never tried."}
    else{cls="ok";h="Good search size";msg=`The chosen setting holds up on new schools (gap ${gap.toFixed(3)} between inner and test score).`}
    $("gs-status").className="status "+cls;$("gs-status").innerHTML=`<span class="lbl">Search health</span><span class="s">${h}</span><p>${msg}</p>`;
    $("gs-tiles").innerHTML=[["Settings",GS.N[i]],["Inner CV ROC AUC",inn[i].toFixed(3),0,"what the search sees"],["Test ROC AUC",te[i].toFixed(3),0,"unseen schools"],["Gap",gap.toFixed(3),gap>.06],["Test accuracy",r.Accuracy.toFixed(3)],["Test PR-AUC",r["PR-AUC"].toFixed(3)]]
      .map(([k,v,b,s])=>`<div class="tile"><span class="k">${k}</span><span class="v${b?" bad":""}">${v}</span>${s?`<span class="s">${s}</span>`:""}</div>`).join("");
    const lo=Math.min(...te,...inn)-.02,hi=Math.max(...te,...inn)+.02;
    lines($("gs-chart"),[{name:"inner",color:"--navy",pts:inn.map((v,j)=>[j,v])},{name:"test",color:"--gold",pts:te.map((v,j)=>[j,v])}],
      {W:700,H:250,xs:GS.N.map((n,j)=>({x:j,label:n})),xmin:0,xmax:7,ymin:lo,ymax:hi,yt:[0,1,2,3,4].map(k=>+(lo+(hi-lo)*k/4).toFixed(3)),yfmt:v=>v.toFixed(3),
       xlabel:"number of settings searched",vx:i,shade:L.map((l,j)=>over(j)?j:-1).filter(j=>j>=0)});
    const pk=SVMPK[L[i]]?.[TN2[t]]||[];
    $("gs-picks").innerHTML=`<p style="margin:0"><b>${GS.D[L[i]]}.</b> Setting chosen in each fold:</p>`+table(["Fold 1","Fold 2","Fold 3","Fold 4","Fold 5"],[pk]);
    $("svm-body").innerHTML=table(["Search setup","Accuracy","Balanced acc.","ROC AUC","PR-AUC"],D.svmtune.filter(x=>x.split==="school"&&x.target===TN2[t]).map(x=>[x.variant,f3(x.Accuracy),f3(x["Balanced acc."]),f3(x["ROC AUC"]),f3(x["PR-AUC"])]),x=>x[0].startsWith(L[i]+"."))}
  $("gs-n").addEventListener("input",e=>{st.i=+e.target.value;draw()});
  segBind("gs-t",v=>{st.t=v;draw()});draw();
  const tw=$("tw");if(tw){const lab=$("tl").closest(".panel"),gs=$("gs");const sh=v=>{lab.hidden=v!=="one";gs.hidden=v!=="grid"};sh("one");segBind("tw",sh)}
}

function tunePanel(){return `<div class="panel"><div class="panel-h"><h3>Default vs tuned</h3></div><div id="tune-cmp"></div></div>
  <div class="panel"><div class="panel-h"><h3>Search results <small>top settings by PR-AUC</small></h3>
  <div class="controls"><div class="seg" id="tune-m"><button data-v="rf" class="on">Random Forest</button><button data-v="xgb">XGBoost</button></div>
  <div class="seg" id="tune-t"><button data-v="Word Identification" class="on">Word ID</button><button data-v="Word Attack">Word Attack</button></div></div></div>
  <div id="tune-body"></div><p class="note">Same 5-fold school-grouped CV. Random Forest: trees {200, 400} × max_depth {10, none} × min_samples_leaf {1, 2, 5}. XGBoost: trees {200, 400} × depth {2, 3} × learning rate {0.03, 0.05}.</p></div>`}
function tuneAfter(){
  const s=[{name:"Word ID",color:C("--a1")},{name:"Word Attack",color:C("--a2")}];
  $("tune-cmp").innerHTML=`<div class="legend">${legend(s)}</div>`+bars([["Random Forest",MET.rf],["Tuned Random Forest",MET.trf],["XGBoost",MET.xgb],["Tuned XGBoost",MET.txgb]].map(([n,m])=>({name:n,vals:[m.wid.pr,m.wda.pr],hl:n==="Tuned XGBoost"})),s,{min:.6,max:.75})+`<p class="note">PR-AUC. Tuned XGBoost (shallow trees, depth 2) is the best result in the project: 0.712 PR-AUC and 0.656 accuracy for Word ID.</p>`;
  const st={m:"rf",t:"Word Identification"};const draw=()=>{const d=(st.m==="rf"?D.rftune:D.xgbtune).filter(r=>r.Target===st.t).slice(0,8);
    const h=st.m==="rf"?["Trees","max_depth","min leaf","PR-AUC","Accuracy"]:["Trees","max_depth","learning rate","PR-AUC","Accuracy"];
    $("tune-body").innerHTML=table(h,d.map(r=>st.m==="rf"?[r.n_estimators,r.max_depth??"none",r.min_samples_leaf,f3(r["Mean PR-AUC"]),f3(r["Mean Accuracy"])]:[r.n_estimators,r.max_depth,r.learning_rate,f3(r["Mean PR-AUC"]),f3(r["Mean Accuracy"])]),(r,i)=>i===0)};
  segBind("tune-m",v=>{st.m=v;draw()});segBind("tune-t",v=>{st.t=v;draw()});draw()}
function fgaPanel(){return `<div class="panel"><div class="panel-h"><h3>Change in PR-AUC when a group is removed</h3>
  <div class="seg" id="fga-t"><button data-v="Word Identification" class="on">Word ID</button><button data-v="Word Attack">Word Attack</button></div></div>
  <div class="legend" id="fga-leg"></div><div id="fga-body"></div>
  <p class="note">Baseline = the tuned model with all 16 features. Negative = removing the group hurts. Reading tests (8 features), Student (Gender, Tx, Age), Classroom (5 features).</p></div>`}
function fgaAfter(){const s=[{name:"Tuned Random Forest",color:C("--a2")},{name:"Tuned XGBoost",color:C("--a1")}];$("fga-leg").innerHTML=legend(s);
  const draw=t=>{const g=["Reading assessment features","Student features","Classroom features"];
  $("fga-body").innerHTML=bars(g.map(x=>({name:x.replace(" features","").replace("assessment","tests"),vals:s.map(m=>D.fga.find(r=>r.Target===t&&r.Model===m.name&&r["Removed group"]===x)["PR-AUC Change"])})),s,{min:-.14,max:.04,fmt:v=>(v>=0?"+":"")+v.toFixed(3),minLabel:"−0.14",maxLabel:"+0.04"})};
  segBind("fga-t",draw);draw("Word Identification")}
function knnPanel(){return `<div class="panel"><div class="panel-h"><h3>kNN next to the other models <small>936 students, seed 42</small></h3>
  <div class="controls"><div class="seg" id="knn-t"><button data-v="RMwidRS_target" class="on">Word ID</button><button data-v="RMwdaRS_target">Word Attack</button></div>
  <div class="seg" id="knn-s"><button data-v="school" class="on">School split</button><button data-v="student">Student split</button></div></div></div>
  <div class="legend" id="knn-leg"></div><div id="knn-body"></div></div>
  <div class="panel"><h3>k chosen in each fold <small>school split</small></h3><div id="knn-k"></div></div>`}
function knnAfter(){const fam={traditional:C("--a1"),neural:C("--a3"),extension:C("--c0")};
  $("knn-leg").innerHTML=legend([{name:"Traditional",color:fam.traditional},{name:"Neural",color:fam.neural},{name:"kNN (extension)",color:fam.extension}])+`<span>dashed = chance</span>`;
  const st={t:"RMwidRS_target",s:"school"};const draw=()=>{const r=D.knn.filter(x=>x.group===st.s&&x.target===st.t).sort((a,b)=>b.balanced_accuracy-a.balanced_accuracy);
    $("knn-body").innerHTML=bars(r.map(x=>({name:({LogisticRegression:"Logistic Regression",XGBoost:"XGBoost",MLP_zero:"MLP (Zeros)",MLP_mean:"MLP (Mean)",MLP_indicator:"MLP (Indicator)",MaskMLP:"MaskMLP",kNN_raw:"kNN on raw features",kNN_MaskMLP_embedding:"kNN on MaskMLP embeddings"})[x.model]||x.model,vals:[x.balanced_accuracy],colors:[fam[x.family]],hl:x.family==="extension"})),[{name:"balanced accuracy"}],{min:.45,max:.65,ref:.5})+`<p class="note">Balanced accuracy (0.50 = chance).</p>`;
    const k=D.knnk.filter(x=>x.group==="school"&&x.target===st.t);
    $("knn-k").innerHTML=table(["Model","Fold 1","Fold 2","Fold 3","Fold 4","Fold 5"],["kNN_raw","kNN_MaskMLP_embedding"].map(m=>[m.replace(/_/g," "),...[1,2,3,4,5].map(f=>k.find(x=>x.model===m&&x.fold===f)?.k??"–")]))};
  segBind("knn-t",v=>{st.t=v;draw()});segBind("knn-s",v=>{st.s=v;draw()});draw()}
function rankPanel(){const P=[1,1,2,1,1,1,2,1],O=[6,6,6,5,5,6,6,5],L=["Word ID · all","Word ID · intervention","Word Attack · all","Word Attack · intervention"];
  const cell=v=>`<td style="text-align:center;font-weight:600;color:var(${v<=2?"--good":"--low"});background:var(${v<=2?"--goodbg":"--lowbg"})">${v}</td>`;
  return `<div class="panel"><h3>MaskMLP's rank: 1st in the paper, last in ours <small>among 6 models, 936 students, accuracy</small></h3>
  <div class="scroll"><table class="mt"><thead><tr><th></th><th colspan="4" style="text-align:center">School split</th><th colspan="4" style="text-align:center">Student split</th></tr>
  <tr><th></th>${[...L,...L].map(l=>`<th style="text-align:center;white-space:normal">${l}</th>`).join("")}</tr></thead>
  <tbody><tr><td><b>Paper</b></td>${P.map(cell).join("")}</tr><tr><td><b>Ours</b></td>${O.map(cell).join("")}</tr></tbody></table></div>
  <div class="grid2"><div class="status ok" style="border-left-color:var(--p)"><span class="lbl">Paper</span><span class="s" style="color:var(--ink)">p = 0.009</span><p>MaskMLP beats the plain MLP (paired t-test over 5 folds, one-sided).</p></div>
  <div class="status bad"><span class="lbl">Ours</span><span class="s">0 of 24 tests significant</span><p>Smallest p = 0.060. MaskMLP is ahead in 9 comparisons and behind in 14.</p></div></div></div>`}
function diagPanel(){return `<div class="panel"><div class="panel-h"><h3>Picking the epoch on the test fold <small>diagnostic only, seed 42, all students</small></h3></div>
  <div class="legend"><span><i style="background:var(--p)"></i>Stop on a validation split (our method)</span><span><i style="background:var(--a3)"></i>Best epoch chosen on the test fold</span></div><div id="dg-body"></div>
  <p class="note">This uses the test labels, so it is not a valid result. It shows how much the choice of training epoch matters: the neural gap to the paper's Table 1 shrinks from −0.080 to −0.025, the most likely reason the paper's numbers are higher. Traditional models have no epochs, so they do not change.</p></div>`}
function diagDraw(){const R=[["Logistic Regression",.609,.609],["XGBoost",.604,.604],["MLP (Mean)",.596,.648],["MLP (Indicator)",.586,.646],["MLP (Zeros)",.591,.641],["MaskMLP",.579,.640]];
  $("dg-body").innerHTML=bars(R.map(r=>({name:r[0],vals:[r[1],r[2]]})),[{name:"validation stop",color:C("--p")},{name:"test-chosen epoch",color:C("--a3")}],{min:.5,max:.7})}
function extraPanel(){
  const st=[["Standard: pretrain on all 6,916 students, 100 epochs (5 seeds)","0.583"],["Pretrain on training students only (5 seeds)","0.585"],
    ["Shorter pretraining: 10 epochs (seed 42)","0.585"],["Shorter pretraining: 5 epochs (seed 42)","0.593"],
    ["Contrastive loss instead of cosine (3 seeds)","0.588"],["SimSiam-style loss, ours (3 seeds)","0.583"],
    ["Evaluated on all 946 labelled students (3 seeds)","0.583"],["Evaluated on the 706 complete students (3 seeds)","0.588"]];
  const iv=[["Logistic Regression","0.630"],["XGBoost","0.628"],["MLP (Indicator)","0.622"],["MLP (Mean)","0.621"],["MLP (Zeros)","0.620"],["MaskMLP","0.613"]];
  return `<div class="panel"><h3>Extra checks <small>accuracy, all students, both splits and both targets</small></h3>
  <div class="grid2"><div><p class="lbl" style="margin:0 0 6px">MaskMLP under each change</p>${table(["Setting","Accuracy"],st,(r,i)=>i===0)}
    <p class="note" style="margin-top:6px">Every version stays between 0.583 and 0.593, always below Logistic Regression (0.609). Across 5 seeds the standard MaskMLP varies by ± 0.010.</p></div>
  <div><p class="lbl" style="margin:0 0 6px">Intervention group only (5 seeds)</p>${table(["Model","Accuracy"],iv,(r)=>r[0]==="MaskMLP")}
    <p class="note" style="margin-top:6px">The paper reports its biggest MaskMLP gain here; in our runs MaskMLP is still last.</p>
    <p class="lbl" style="margin:12px 0 6px">Checks against the paper's data</p>
    <ul class="pts" style="font-size:14px"><li>The paper's "AUC" equals balanced accuracy in 10 of 10 table rows, to 4 decimals.</li>
    <li>The 936-student rule rebuilt; 230 of them still miss a classroom feature.</li><li>Labels rebuilt from raw scores: 946 of 946 match.</li>
    <li>Pretraining data: all 6,916 students rebuilt from the raw file, 115,651 values compared, 0 mismatches.</li></ul></div></div></div>`}
function robustPanel(){return `<div class="panel"><div class="panel-h"><h3>Balanced accuracy under stress</h3>
  <div class="seg" id="rb-e"><button data-v="missing_at_test" class="on">Values hidden at test</button><button data-v="missing_tests">Whole tests missing</button><button data-v="label_fraction">Scarce labels</button></div></div>
  <div class="legend" id="rb-leg"></div><label class="lv" style="color:var(--ink)"><input type="checkbox" id="rb-fix" style="width:auto"> Also show the MaskMLP fine-tuning fixes (dashed)</label><svg id="rb-chart" class="lc" role="img" aria-label="Robustness chart"></svg><p class="note" id="rb-note"></p></div>
  <div class="panel"><h3>Verdict</h3><p>No MaskMLP version is the best model in any scenario. The plain MLP with mean filling degrades least as values go missing; Logistic Regression copes best with missing tests and scarce labels. Averaged over 3 seeds, both splits, both targets and 5 folds.</p></div>`}
function robustAfter(){const ms0=[["LogisticRegression","Logistic Regression","--a1"],["XGBoost","XGBoost","--a2"],["MLP_mean","MLP (Mean)","--a3"],["MaskMLP","MaskMLP","--c0"]];const FIX=[["MaskMLP_maskft","MaskMLP masked fine-tuning","--c0","6 4"],["MaskMLP_frozen","MaskMLP frozen encoder","--low","2 4"],["MaskMLP_lowlr","MaskMLP lower encoder lr","--p","8 3 2 3"]];let ms=ms0,cur="missing_at_test";
  $("rb-leg").innerHTML=legend(ms.map(m=>({name:m[1],color:C(m[2])})))+"<span>dashed = chance</span>";
  const NOTE={missing_at_test:"Share of each test student's known inputs hidden at random.",missing_tests:"Every score from 0, 1 or 2 of the four fall tests hidden, as when a child is absent on a test day.",label_fraction:"Fine-tuning on only part of the labelled students; MaskMLP still pretrains on all 6,916."};
  const draw=e=>{cur=e;ms=$("rb-fix").checked?ms0.concat(FIX):ms0;$("rb-leg").innerHTML=legend(ms.map(m=>({name:m[1],color:C(m[2])})))+"<span>dashed = chance</span>";const get=(m,c)=>{const ex=(e==="missing_tests"&&c===0)?"missing_at_test":e;const r=D.robust.find(x=>x.e===ex&&x.m===m&&Math.abs(x.c-c)<1e-9);return r?.ba};
    const cs=e==="missing_at_test"?[0,.1,.25,.4,.5]:e==="missing_tests"?[0,1,2]:[.1,.25,.5,1];
    const lab=c=>e==="missing_tests"?`${c} test${c===1?"":"s"}`:`${Math.round(c*100)}%`;
    lines($("rb-chart"),ms.map(m=>({name:m[1],color:m[2],dash:m[3],pts:cs.map(c=>[c,get(m[0],c)]).filter(p=>p[1]!=null)})),{W:640,H:260,xs:cs.map(c=>({x:c,label:lab(c)})),ymin:.48,ymax:.62,yt:[.5,.54,.58,.62],yfmt:v=>v.toFixed(2),ref:.5,xlabel:e==="label_fraction"?"labelled students used":e==="missing_tests"?"tests missing":"inputs hidden"});
    $("rb-note").textContent=NOTE[e]};
  segBind("rb-e",draw);$("rb-fix").addEventListener("change",()=>draw(cur));draw("missing_at_test")}

/* ---------- rail + detail ---------- */
let cur={paper:"lr",extended:"lasso"};
function rail(id,groups,sec){const box=$(id);box.className="picker";
  box.innerHTML=`<label for="${id}-sel">Select a model</label><select id="${id}-sel">${groups.map(([o,ks])=>ks.map(k=>`<option value="${k}">${MODELS[k].name}</option>`).join("")).join("")}</select><span class="who2" id="${id}-who"></span>`;
  $(id+"-sel").addEventListener("change",e=>go("#"+sec+"-"+e.target.value));
  box.insertAdjacentHTML("afterend",`<div id="${id}-sum"></div>`)}
function showModel(sec,k){cur[sec]=k;const railId=sec==="paper"?"paper-rail":"ext-rail",det=sec==="paper"?"paper-detail":"ext-detail";
  $(railId+"-sel").value=k;const tm=TEAM[MODELS[k].owner];$(railId+"-who").innerHTML=`<span class="dot" style="background:${C(tm.c)}"></span>${tm.name}`;
  parkWidgets();$("paper-detail").hidden=false;$("ext-detail").hidden=false;$("paper-detail").innerHTML="";$("ext-detail").innerHTML="";$("paper-rail-sum").innerHTML="";$("ext-rail-sum").innerHTML="";sumRender(sec,k);const r=MODELS[k].render();$(det).innerHTML=r.html;r.after&&r.after();tabify($(det))}
function mount(wid,slot){$(slot).appendChild($(wid))}
function parkWidgets(){["w-pred","w-dt","w-tsne","w-cov"].forEach(w=>$("lib").appendChild($(w)))}

/* ---------- tuning lab (RF, XGBoost, SVM, LR, kNN) ---------- */
function labPanel(sw){return `<div class="panel"><div class="panel-h"><h3>Tune it yourself <small>every setting precomputed on the same 706 students and school folds</small></h3>${sw?`<div class="seg" id="tl-model"><button data-v="xgb" class="on">XGBoost</button><button data-v="rf">Random Forest</button></div>`:""}</div><div id="tl"></div></div>`}
const PNAME={n_estimators:"Number of trees",max_depth:"max_depth",min_samples_leaf:"Min students per leaf",learning_rate:"Learning rate",kernel:"Kernel",C:"C",gamma:"gamma",penalty:"Penalty",n_neighbors:"k (neighbours)",weights:"Neighbour weights"};
const PHINT={n_estimators:"more trees = steadier vote",max_depth:"deeper = more complex trees",min_samples_leaf:"bigger = simpler trees",learning_rate:"smaller = slower, more careful steps",C:"bigger C = weaker penalty, more complex",gamma:"bigger = wigglier RBF boundary",n_neighbors:"small k memorizes, big k smooths",penalty:"L1 = Lasso, L2 = Ridge",kernel:"linear = straight, RBF = curved boundary",weights:"distance = closer neighbours count more"};
const PLAB={l1:"L1 (Lasso)",l2:"L2 (Ridge)",linear:"Linear",rbf:"RBF",uniform:"Equal",distance:"By distance",none:"none"};
const TLDEF={rf:{n_estimators:200,max_depth:"none",min_samples_leaf:5},xgb:{n_estimators:200,max_depth:2,learning_rate:0.03}};
function tuneLab(m,init,sw){
  if(sw)segBind("tl-model",v=>tuneLab(v,TLDEF[v],false));
  const G=TL[m].grid,keys=Object.keys(G),num=k=>G[k].length>2;
  const st={t:"RMwidRS",x:keys.find(num),...init};
  const lin=()=>m==="svm"&&st.kernel==="linear";
  const key=o=>o.t+"|"+keys.map(k=>m==="svm"&&k==="gamma"&&o.kernel==="linear"?"none":String(o[k])).join("|");
  const row=o=>TL[m].rows[key(o)];
  const lab=v=>PLAB[v]??String(v);
  $("tl").innerHTML=`<div class="controls" id="tl-ctl"></div>
    <div class="health"><div class="status" id="tl-status"></div><div class="tiles sm" id="tl-tiles"></div></div>
    <div class="tl-row"><div class="panel" style="padding:12px 14px;background:var(--bg);margin:0">
      <div class="panel-h"><h3 style="font-size:17px">Train vs test as <span id="tl-xname"></span> changes</h3>
        <span class="legend"><span><i style="background:var(--navy);height:4px"></i>Train</span><span><i style="background:var(--gold);height:4px"></i>Test (unseen schools)</span><span><i style="background:var(--lowbg)"></i>Gap &gt; 0.10</span></span></div>
      <div class="ctl"${keys.filter(num).length<2?" hidden":""}><span class="lbl">X-axis</span><div class="seg" id="tl-x" style="width:fit-content">${keys.filter(num).map(k=>`<button data-v="${k}"${k===st.x?' class="on"':""}>${PNAME[k]}</button>`).join("")}</div></div>
      <div class="scroll"><svg id="tl-chart" class="lc" style="min-width:480px;max-width:640px" role="img" aria-label="Accuracy as the setting changes"></svg></div>
      <div id="tl-best" class="note" hidden></div></div>
    <div class="panel" style="padding:12px 14px;margin:0"><h3 style="font-size:17px" id="tl-imph"></h3><div id="tl-imp"></div></div></div>`;
  function ctl(){
    $("tl-ctl").innerHTML=`<div class="ctl"><span class="lbl">Target</span><div class="seg" id="tl-t"><button data-v="RMwidRS"${st.t==="RMwidRS"?' class="on"':""}>Word ID</button><button data-v="RMwdaRS"${st.t==="RMwdaRS"?' class="on"':""}>Word Attack</button></div></div>`+
      keys.map(k=>{const vs=G[k],off=m==="svm"&&k==="gamma"&&lin();
        if(num(k))return `<div class="ctl wide" style="flex:1 1 200px${off?";opacity:.4":""}"><label class="lbl" for="tl-${k}">${PNAME[k]} <b class="mono" style="font-size:16px;color:var(--ink);margin-left:4px">${off?"not used":lab(st[k])}</b></label>
          <input type="range" id="tl-${k}" data-k="${k}" min="0" max="${vs.length-1}" step="1" value="${vs.map(String).indexOf(String(st[k]))}"${off?" disabled":""}>
          <div class="hint2"><span>${lab(vs[0])}</span><span>${PHINT[k]||""}</span><span>${lab(vs[vs.length-1])}</span></div></div>`;
        return `<div class="ctl"><span class="lbl">${PNAME[k]}</span><div class="seg" id="tl-s-${k}">${vs.map(v=>`<button data-k="${k}" data-v="${v}"${String(v)===String(st[k])?' class="on"':""}>${lab(v)}</button>`).join("")}</div></div>`}).join("");
    segBind("tl-t",v=>{st.t=v;draw()});
    keys.forEach(k=>{if(num(k))$("tl-"+k).addEventListener("input",e=>{st[k]=G[k][+e.target.value];ctlLabels();draw()});
      else segBind("tl-s-"+k,v=>{st[k]=G[k].find(x=>String(x)===v);if(lin()&&st.x==="gamma")st.x="C";ctl();draw()})});
  }
  function ctlLabels(){keys.filter(num).forEach(k=>{const l=document.querySelector(`label[for="tl-${k}"] b`);if(l)l.textContent=(m==="svm"&&k==="gamma"&&lin())?"not used":lab(st[k])})}
  segBind("tl-x",v=>{if(lin()&&v==="gamma")return;st.x=v;draw()});
  function draw(){
    const r=row(st);if(!r)return;const gap=r.tr-r.te;
    let cls,h,msg;if(gap>.10){cls="bad";h="Overfitting";msg=`Train is ${(gap*100).toFixed(0)} points above test: it memorizes the training schools.`}
    else if(gap>.06){cls="warn";h="Starting to overfit";msg=`A ${(gap*100).toFixed(1)}-point gap between train and test.`}
    else if(r.te<.56){cls="warn";h="Underfitting";msg="Train and test are both low: the model is too simple or too constrained."}
    else if(gap>.04){cls="warn";h="Borderline";msg=`A ${(gap*100).toFixed(1)}-point gap: close to the line, within normal fold-to-fold variation.`}
    else{cls="ok";h="Healthy fit";msg=`Train and test within ${(gap*100).toFixed(1)} points.`}
    $("tl-status").className="status "+cls;$("tl-status").innerHTML=`<span class="lbl">Model health</span><span class="s">${h}</span><p>${msg}</p>`;
    $("tl-tiles").innerHTML=[["Train acc",r.tr.toFixed(3)],["Test acc",r.te.toFixed(3),0,`± ${r.sd.toFixed(3)}`],["Gap",gap.toFixed(3),gap>.1]]
      .map(([k,v,b,s])=>`<div class="tile"><span class="k">${k}</span><span class="v${b?" bad":""}">${v}</span>${s?`<span class="s">${s}</span>`:""}</div>`).join("");
    // curve
    $("tl-x").querySelectorAll("button").forEach(b=>{b.classList.toggle("on",b.dataset.v===st.x);b.disabled=lin()&&b.dataset.v==="gamma"});
    $("tl-xname").textContent=PNAME[st.x];
    const vs=G[st.x],pts=vs.map((v,i)=>[i,row({...st,[st.x]:v})]).filter(p=>p[1]);
    lines($("tl-chart"),[{name:"train",color:"--navy",pts:pts.map(p=>[p[0],p[1].tr])},{name:"test",color:"--gold",pts:pts.map(p=>[p[0],p[1].te])}],
      {W:700,H:250,xs:vs.map((v,i)=>({x:i,label:lab(v)})),xmin:0,xmax:vs.length-1,ymin:.45,ymax:1,yt:[.5,.6,.7,.8,.9,1],yfmt:v=>v.toFixed(1),xlabel:PNAME[st.x],
       vx:vs.map(String).indexOf(String(st[st.x])),shade:pts.filter(p=>p[1].tr-p[1].te>.1).map(p=>p[0])});
    // best in grid
    let best=null;for(const [k2,v] of Object.entries(TL[m].rows)){if(!k2.startsWith(st.t+"|"))continue;if(!best||v.roc>best[1].roc)best=[k2,v]}
    const bp=best[0].split("|").slice(1);
    $("tl-best").innerHTML=`Best ROC AUC anywhere in this grid: <b class="mono">${best[1].roc.toFixed(3)}</b> (test acc ${best[1].te.toFixed(3)}) at ${keys.map((k,i)=>(m==="svm"&&k==="gamma"&&bp[0]==="linear")?"":`${PNAME[k]} ${lab(bp[i])}`).filter(Boolean).join(", ")}.
      <button id="tl-go" style="margin-left:6px;padding:3px 10px;font-size:13px">Use it</button><br>Picking it this way peeks at the test folds, so it is optimistic. The notebooks choose settings inside the training folds only.`;
    $("tl-go").onclick=()=>{keys.forEach((k,i)=>{if(!(m==="svm"&&k==="gamma"&&bp[0]==="linear"))st[k]=G[k].find(x=>String(x)===bp[i])});ctl();draw()};
    // cm
    const [tn,fp,fn,tp]=r.cm,tot=tn+fp+fn+tp,c=(v,ok,l)=>`<div class="c ${ok?"ok":"no"}">${v}<small>${l} · ${(v/tot*100).toFixed(0)}%</small></div>`;
    void `<span></span><span class="h">Predicted low</span><span class="h">Predicted high</span><span class="rh">Actual low</span>${c(tn,1,"correct")}${c(fp,0,"false alarm")}<span class="rh">Actual high</span>${c(fn,0,"missed")}${c(tp,1,"correct")}`;
    // importance / coefficients
    if(r.imp){$("tl-imph").textContent="Feature importance";const top=r.imp.map((v,i)=>[i,v]).sort((a,b)=>b[1]-a[1]).slice(0,8),mx=Math.max(...top.map(a=>a[1]),.001);
      $("tl-imp").innerHTML=bars(top.map(([i,v])=>({name:META[F[i]][0],vals:[v]})),[{name:"importance"}],{min:0,max:mx,axis:false,fmt:v=>v.toFixed(3)})+`<p class="note">Top 8, from the model refitted on all 706 students.</p>`}
    else if(r.coef){$("tl-imph").textContent=`Coefficients · ${r.nz} of 16 features used`;const rows=r.coef.map((v,i)=>[i,v]).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).slice(0,8),mx=Math.max(...rows.map(a=>Math.abs(a[1])),.05)*1.05;
      $("tl-imp").innerHTML=bars(rows.map(([i,v])=>({name:META[F[i]][0],vals:[v],colors:[v>=0?C("--good"):C("--low")]})),[{name:"coef"}],{min:-mx,max:mx,axis:false,fmt:v=>(v>=0?"+":"")+v.toFixed(2)})+`<p class="note">Top 8 by size. With L1 and small C, weak features drop to exactly 0.</p>`}
    else{$("tl-imph").textContent="Precision and recall";const [tn2,fp2,fn2,tp2]=r.cm,pr=tp2/(tp2+fp2),rc=tp2/(tp2+fn2);
      $("tl-imp").innerHTML=bars([{name:"Precision",vals:[pr]},{name:"Recall",vals:[rc]}],[{name:""}],{min:0,max:1})+`<p class="note">${m==="svm"?(st.kernel==="linear"?"":"An SVM with an RBF kernel has no per-feature weights."):"kNN has no feature weights: it only compares distances."} Recall = share of high-growth students it catches.</p>`}
  }
  ctl();draw();
}

/* ---------- Metrics panel (ROC AUC, confusion matrix, precision & recall, error metrics) ---------- */
const MXMAP={lr:{p:["lr"]},linr:{p:["linr"]},dt:{p:["dt"]},dtr:{p:["dtr"]},lasso:{p:["lasso"]},ridge:{p:["ridge"]},svm:{p:["svm"]},
  rf:{p:["rf"]},xgb:{p:["xgb"]},nb:{p:["nb"]},tune:{p:["txgb","trf"]},mlp:{f:["MLP_zero","MLP_mean","MLP_indicator"]},mask:{f:["MaskMLP"]},knn:{f:["kNN_raw","kNN_MaskMLP_embedding"]}};
const MXN={lr:"Logistic Regression",linr:"Linear Regression",dt:"Decision Tree",dtr:"Decision Tree Regressor",lasso:"Lasso",ridge:"Ridge",svm:"SVM",rf:"Random Forest",xgb:"XGBoost",nb:"Naive Bayes",
  trf:"Tuned Random Forest",txgb:"Tuned XGBoost",MLP_zero:"MLP (Zeros)",MLP_mean:"MLP (Mean)",MLP_indicator:"MLP (Indicator)",MaskMLP:"MaskMLP",kNN_raw:"kNN raw",kNN_MaskMLP_embedding:"kNN on embeddings"};
function rocPts(s,y){const o=s.map((v,i)=>i).sort((a,b)=>s[b]-s[a]),P=y.reduce((a,b)=>a+b,0),N=y.length-P;let tp=0,fp=0;const pts=[[0,0]];
  o.forEach((i,j)=>{y[i]?tp++:fp++;if(j===o.length-1||s[o[j+1]]!==s[i])pts.push([fp/N,tp/P])});return pts}
const auc=pts=>pts.reduce((a,p,i)=>i?a+(p[0]-pts[i-1][0])*(p[1]+pts[i-1][1])/2:0,0);
function prPts(s,y){const o=s.map((v,i)=>i).sort((a,b)=>s[b]-s[a]),P=y.reduce((a,b)=>a+b,0);let tp=0,fp=0;const pts=[];
  o.forEach((i,j)=>{y[i]?tp++:fp++;if(j===o.length-1||s[o[j+1]]!==s[i])pts.push([tp/P,tp/(tp+fp)])});return pts}
const ap=pts=>pts.reduce((a,p,i)=>a+(p[0]-(i?pts[i-1][0]:0))*p[1],0);
function perFold(d,fn){const r=[];for(let f=1;f<=5;f++){const ix=d.f.map((v,i)=>v===f?i:-1).filter(i=>i>=0);r.push(fn(ix.map(i=>d.s[i]),ix.map(i=>d.y[i])))}return r.reduce((a,b)=>a+b,0)/r.length}
const thin=(p,n=160)=>p.length<=n?p:p.filter((_,i)=>i%Math.ceil(p.length/n)===0||i===p.length-1);
function cmAt(d,t){let tn=0,fp=0,fn=0,tp=0;d.s.forEach((v,i)=>{const p=v>=t?1:0,y=d.y[i];if(p&&y)tp++;else if(p)fp++;else if(y)fn++;else tn++});return [tn,fp,fn,tp]}
function mxButton(k){return MXMAP[k]?`<button id="mx-btn" class="mxb" aria-expanded="false">Metrics</button>`:""}
function mxBind(k){if(!MXMAP[k])return;const b=$("mx-btn");b.onclick=()=>{const box=$("mx");const open=box.hidden;box.hidden=!open;["paper-detail","ext-detail"].forEach(i=>{if($(i))$(i).hidden=open});b.classList.toggle("on",open);b.setAttribute("aria-expanded",open);if(open)mxRender(k)}}
function mxRender(k){
  const map=MXMAP[k],vars=map.p||map.f,isF=!map.p;
  const st={v:vars[0],t:"RMwidRS",tab:"pr",thr:null};
  $("mx").innerHTML=`<div class="panel"><div class="panel-h"><h3>Metrics <small>school-grouped 5-fold CV, unseen schools only</small></h3>
    <div class="controls">${vars.length>1?`<div class="seg" id="mx-v">${vars.map((v,i)=>`<button data-v="${v}"${i?"":' class="on"'}>${MXN[v]}</button>`).join("")}</div>`:""}
    <div class="seg" id="mx-t"><button data-v="RMwidRS" class="on">Word ID</button><button data-v="RMwdaRS">Word Attack</button></div></div></div>
    <div class="seg" id="mx-tab" style="justify-self:start"><button data-v="pr" class="on">Precision &amp; recall</button><button data-v="err">Error metrics</button>${k==="lr"?'<button data-v="corr">Correlation matrix</button>':""}</div>
    <div id="mx-thr" class="thr-sm"></div><div id="mx-body"></div><p class="note" id="mx-note"></p></div>`;
  const D0=()=>isF?MX.fold[st.v][st.t]:MX.pred[st.v][st.t];
  function thrCtl(){const d=D0();if(isF||st.tab==="roc"||st.tab==="corr"){$("mx-thr").innerHTML="";return}
    const g=d.kind==="gain";if(st.thr==null)st.thr=d.thr;
    $("mx-thr").innerHTML=`<div class="ctl wide" style="max-width:520px"><label class="lbl" for="mx-th">Decision threshold <b class="mono" style="font-size:16px;color:var(--ink);margin-left:4px">${g?(st.thr>0?"+":"")+st.thr.toFixed(1)+" points":st.thr.toFixed(2)}</b>
      <button id="mx-reset" style="margin-left:8px;padding:2px 10px;font-size:12px">Reset to ${g?"0":d.thr}</button></label>
      <input type="range" id="mx-th" min="${g?-15:0}" max="${g?15:1}" step="${g?.5:.01}" value="${st.thr}">
      <div class="hint2"><span>${g?"−15 (label more students high)":"0 (everyone high)"}</span><span>${g?"+15":"1 (no one high)"}</span></div></div>`;
    $("mx-th").oninput=e=>{st.thr=+e.target.value;thrCtl();body()};$("mx-reset").onclick=()=>{st.thr=d.thr;thrCtl();body()}}
  function body(){const d=D0(),B=$("mx-body"),N=$("mx-note");
    if(B.contains($("w-cov")))$("lib").appendChild($("w-cov"));
    if(st.tab==="corr"){B.innerHTML="";B.appendChild($("w-cov"));cvDraw();N.textContent="Correlation between the 16 input features over the 706 students. Shown here because correlated features can make Logistic Regression coefficients unstable. No pair goes above 0.75 and the highest VIF is 3.4 (SAtoS), so multicollinearity is only moderate. Hover a cell for the pair.";return}
    const tl=(a)=>`<div class="tiles">${a.map(([k2,v,s])=>`<div class="tile"><span class="k">${k2}</span><span class="v">${v}</span>${s?`<span class="s">${s}</span>`:""}</div>`).join("")}</div>`;
    if(isF){const r=d,rate=v=>(v*100).toFixed(1)+"%";
      if(st.tab==="roc")B.innerHTML=tl([["ROC AUC",f3(r.roc_auc),"mean of 5 test folds"],["Balanced accuracy",f3(r.balanced_accuracy),"= the paper's \"AUC\""]]);
      if(st.tab==="cm")B.innerHTML=`<div class="cm" style="max-width:560px"><span></span><span class="h">Predicted low</span><span class="h">Predicted high</span><span class="rh">Actual low</span><div class="c ok">${rate(r.specificity)}<small>correct (specificity)</small></div><div class="c no">${rate(1-r.specificity)}<small>false alarm</small></div><span class="rh">Actual high</span><div class="c no">${rate(1-r.sensitivity)}<small>missed</small></div><div class="c ok">${rate(r.sensitivity)}<small>correct (recall)</small></div></div>`;
      if(st.tab==="pr")B.innerHTML=tl([["Recall (sensitivity)",f3(r.sensitivity),"high-growth caught"],["PR-AUC",f3(r.pr_auc)],["Accuracy",f3(r.accuracy)]]);
      if(st.tab==="err")B.innerHTML=tl([["Error rate",f3(1-r.accuracy),"1 − accuracy"],["False alarm rate",f3(1-r.specificity),"1 − specificity"],["Miss rate",f3(1-r.sensitivity),"1 − recall"],["Balanced error",f3(1-r.balanced_accuracy)]]);
      N.textContent=`Averages over the 5 school folds of Supriya's seed-42 run (936 students). The repo keeps per-fold scores but not per-student predictions, so the matrix shows row percentages and curves can't be drawn.`;return}
    const g=d.kind==="gain",t=st.thr??d.thr,cm=cmAt(d,t),[tn,fp,fn,tp]=cm,tot=tn+fp+fn+tp;
    const prec=tp/(tp+fp||1),rec=tp/(tp+fn||1),spec=tn/(tn+fp||1),f1=2*prec*rec/(prec+rec||1),acc=(tp+tn)/tot;
    if(st.tab==="roc"){const pts=rocPts(d.s,d.y),fa=perFold(d,(s,y)=>auc(rocPts(s,y)));
      B.innerHTML=`<div class="side" style="grid-template-columns:minmax(0,1fr) minmax(0,260px)"><svg id="mx-c" class="lc" role="img" aria-label="ROC curve"></svg>${tl([["ROC AUC",f3(fa),"mean of 5 test folds"],["Pooled AUC",f3(auc(pts)),"all test students together"]])}</div>`;
      lines($("mx-c"),[{name:"chance",color:"--p",dash:"5 4",nodots:true,pts:[[0,0],[1,1]]},{name:"roc",color:"--navy",nodots:true,w:2.6,pts:thin(pts)}],
        {W:520,H:340,xs:[0,.25,.5,.75,1].map(x=>({x,label:x})),xmin:0,xmax:1,ymin:0,ymax:1,yt:[0,.25,.5,.75,1],xlabel:"False positive rate (low-growth students flagged high)",pt:[1-spec,rec]});
      N.innerHTML=`The curve shows every possible threshold. Dashed = random guessing (AUC 0.5). The orange dot is the current threshold (${g?"predicted gain vs the control bar":"probability 0.5"}). Y-axis: true positive rate (recall).`}
    if(st.tab==="cm"){const c=(v,ok,l)=>`<div class="c ${ok?"ok":"no"}">${v}<small>${l} · ${(v/tot*100).toFixed(0)}%</small></div>`;
      B.innerHTML=`<div class="side" style="grid-template-columns:minmax(0,1fr) minmax(0,260px)"><div class="cm"><span></span><span class="h">Predicted low growth</span><span class="h">Predicted high growth</span><span class="rh">Actual low</span>${c(tn,1,"true negative")}${c(fp,0,"false positive")}<span class="rh">Actual high</span>${c(fn,0,"false negative")}${c(tp,1,"true positive")}</div>
        ${tl([["Accuracy",f3(acc)],["Students",tot]])}</div>`;
      N.textContent="Every student appears once, scored by the model that never saw their school. Move the threshold to trade false positives for false negatives."}
    if(st.tab==="pr"){const pts=prPts(d.s,d.y),fa=perFold(d,(s,y)=>ap(prPts(s,y))),base=d.y.reduce((a,b)=>a+b,0)/d.y.length;
      B.innerHTML=`<div class="side" style="grid-template-columns:minmax(0,1fr) minmax(0,260px)"><svg id="mx-c" class="lc" role="img" aria-label="Precision-recall curve"></svg>${tl([["Precision",f3(prec),"flagged high that really are"],["Recall",f3(rec),"high-growth students caught"],["PR-AUC",f3(fa),"mean of 5 folds"]])}</div>`;
      lines($("mx-c"),[{name:"base",color:"--p",dash:"5 4",nodots:true,pts:[[0,base],[1,base]]},{name:"pr",color:"--a2",nodots:true,w:2.6,pts:thin(pts)}],
        {W:520,H:340,xs:[0,.25,.5,.75,1].map(x=>({x,label:x})),xmin:0,xmax:1,ymin:.3,ymax:1,yt:[.4,.6,.8,1],yfmt:v=>v.toFixed(1),xlabel:"Recall",pt:[rec,prec]});
      N.innerHTML=`Dashed line = precision of guessing (the share of high-growth students, ${(base*100).toFixed(0)}%). Y-axis: precision. Orange dot = current threshold.`}
    if(st.tab==="err"){
      if(g){const pg=d.pg,tg=d.tg,e=pg.map((v,i)=>v-tg[i]),mae=e.reduce((a,v)=>a+Math.abs(v),0)/e.length,mse=e.reduce((a,v)=>a+v*v,0)/e.length;
        B.innerHTML=tl([["MAE",mae.toFixed(2),"points of gain"],["MSE",mse.toFixed(1),"points²"],["RMSE",Math.sqrt(mse).toFixed(2),"points of gain"],["Error rate",f3(1-acc),"wrong labels"],["False positive rate",f3(1-spec)],["False negative rate",f3(1-rec)]]);
        N.textContent="MAE, MSE and RMSE measure how far the predicted gain is from the real gain (a regressor predicts a number). Error rate counts wrong high/low labels at the current threshold."}
      else{const p=d.s,y=d.y,isP=p.every(v=>v>=0&&v<=1);
        const ae=p.map((v,i)=>Math.abs(v-y[i])),mae=ae.reduce((a,b)=>a+b,0)/ae.length,mse=ae.reduce((a,v)=>a+v*v,0)/ae.length,
          ll=-p.reduce((a,v,i)=>{const q=Math.min(1-1e-6,Math.max(1e-6,v));return a+(y[i]?Math.log(q):Math.log(1-q))},0)/p.length;
        B.innerHTML=tl([["Error rate",f3(1-acc),"wrong labels"],["False positive rate",f3(1-spec)],["False negative rate",f3(1-rec)]].concat(isP?[["Brier score (MSE)",mse.toFixed(3),"of the probability"],["MAE",mae.toFixed(3),"of the probability"],["RMSE",Math.sqrt(mse).toFixed(3),"of the probability"],["Log loss",ll.toFixed(3)]]:[]));
        N.textContent="For a classifier, MSE of the predicted probability against the true 0/1 label is the Brier score; lower is better (0.25 = always saying 50%). Log loss is what Logistic Regression minimizes."}}
    if(MX.pred[st.v][st.t].recomputed)N.innerHTML+=` <b>Recomputed</b> with Megha's settings on the same 706 students and school folds; can differ from her notebook by about 0.02.`;
  }
  if(vars.length>1)segBind("mx-v",v=>{st.v=v;st.thr=null;thrCtl();body()});
  segBind("mx-t",v=>{st.t=v;st.thr=null;thrCtl();body()});
  segBind("mx-tab",v=>{st.tab=v;thrCtl();body()});
  thrCtl();body();
}


const TABNAME=[["MaskMLP's rank","Rank vs paper"],["Picking the epoch","Epoch diagnostic"],["How an SVM draws","The road (margin)"],["Try it","Try it"],["Tune it yourself","Tune it yourself"],["Explore depth","Explore depth"],["How it works","How it works"],["Coefficients","Coefficients"],["Permutation","Feature importance"],["Leave-one","Feature importance"],
 ["Accuracy: paper","Paper vs ours"],["Embedding collapse","Embedding collapse"],["Pretraining loss","Loss ablation"],["How much tuning","Tuning setups"],["Default vs tuned","Default vs tuned"],["Search results","Search results"],
 ["Change in PR-AUC","Ablation"],["kNN next","Comparison"],["k chosen","k per fold"],["Balanced accuracy under","Stress test"],["Verdict","Verdict"],["Takeaway","Takeaway"],["Train vs test","Explore depth"]];
function tabify(det){const kids=[...det.children];if(kids.length<2)return;
  const name=c=>{const h=c.querySelector("h3");const t=h?(h.childNodes[0]?.textContent||h.textContent).trim():"Details";const m=TABNAME.find(([p])=>t.startsWith(p));return m?m[1]:t.slice(0,28)};
  const bar=document.createElement("div");bar.className="seg mtabs";bar.id=det.id+"-tabs";
  bar.innerHTML=kids.map((c,i)=>`<button data-v="${i}"${i?"":' class="on"'}>${name(c)}</button>`).join("");det.prepend(bar);
  const show=i=>kids.forEach((c,j)=>c.hidden=j!==+i);show(0);segBind(bar.id,show)}
/* ---------- selected-model summary (paper / extended) ---------- */
const SUMLIST={paper:[["lr"],["linr"],["dt"],["dtr"],["rf"],["xgb"],["mlp","mlpz","MLP (Zeros / Mean)"],["mlp","mlpi","MLP (Indicator)"],["mask"]],
  extended:[["lasso"],["ridge"],["svm"],["nb"],["tune","trf","Tuned Random Forest"],["tune","txgb","Tuned XGBoost"],["knn","knn","kNN on raw features (936 students)"],["lr","lr","Logistic Regression (reference)"]]};
const SUMK={paper:"acc",extended:"acc"};
function sumRender(sec,k){const id=(sec==="paper"?"paper-rail":"ext-rail")+"-sum",m=MODELS[k],me=m.met?MET[m.met]:null;
  const draw=()=>{const mk=SUMK[sec],s=[{name:"Word ID",color:C("--a1")},{name:"Word Attack",color:C("--a2")}];
    const rows=SUMLIST[sec].map(([mm,mt,n])=>{const x=MET[mt||MODELS[mm].met];return {name:n||MODELS[mm].name,link:`#${MODELS[mm].sec==="paper"?"paper":"extended"}-${mm}`,dot:C(TEAM[MODELS[mm].owner].c),vals:[x.wid[mk],x.wda[mk]],avg:(x.wid[mk]+x.wda[mk])/2,hl:mm===k}}).sort((a,b)=>b.avg-a.avg);
    $(id+"-c").innerHTML=`<div class="legend">${legend(s)}</div>`+bars(rows,s,{min:mk==="acc"?.5:.55,max:mk==="acc"?.7:.75,ref:mk==="acc"?MET.lr.wid.acc:MET.lr.wid.pr})};
  const tiles=me?`<div class="tiles top"><div class="tile"><span class="k">Word ID accuracy</span><span class="v">${f3(me.wid.acc)}</span></div><div class="tile"><span class="k">Word ID PR-AUC</span><span class="v">${f3(me.wid.pr)}</span></div><div class="tile"><span class="k">Word Attack accuracy</span><span class="v">${f3(me.wda.acc)}</span></div><div class="tile"><span class="k">Word Attack PR-AUC</span><span class="v">${f3(me.wda.pr)}</span></div></div>`
    :`<p class="note">${m.name} is an analysis, not a single model, so it has no one score. Its results are below.</p>`;
  const tm=TEAM[m.owner];
  $(id).innerHTML=`<div class="panel"><div class="panel-h"><div style="display:grid;gap:2px"><span class="tag"><span class="dot" style="background:${C(tm.c)}"></span>${tm.name} · ${m.fam}</span><h3 style="font-size:24px">${m.name}</h3></div>${mxButton(k)}</div>${tiles}</div><div id="mx" hidden style="margin-top:16px"></div>`;mxBind(k)}

/* ---------- overview ---------- */
function overview(){
  void Object.entries(TEAM).map(([k,t])=>{const p=(PAPER.find(g=>g[0]===k)||[0,[]])[1],x=(EXT.find(g=>g[0]===k)||[0,[]])[1];
    return `<div class="member" style="--c:${C(t.c)}"><h4>${t.name}</h4><p>${t.role}</p><div class="links">${p.map(m=>`<a href="#paper-${m}">${MODELS[m].name}</a>`).join("")}${x.map(m=>`<a href="#extended-${m}">${MODELS[m].name}</a>`).join("")}</div></div>`}).join("");
  const s=[{name:"Word ID",color:C("--a1")},{name:"Word Attack",color:C("--a2")}];
  const list=[["lr","paper"],["linr","paper"],["dt","paper"],["dtr","paper"],["rf","paper"],["xgb","paper"],["mlp","paper","mlpz","MLP (Zeros / Mean)"],["mlp","paper","mlpi","MLP (Indicator)"],["mask","paper"],
    ["lasso","extended"],["ridge","extended"],["svm","extended"],["nb","extended"],["tune","extended","trf","Tuned Random Forest"],["tune","extended","txgb","Tuned XGBoost"]];
  const OV={k:"acc",sel:0};const nm=e=>e[3]||MODELS[e[0]].name;
  const sel=$("ov-sel");
  sel.innerHTML=[["paper","Replicated from the paper"],["extended","Extended models"]].map(([sec,lab])=>`<optgroup label="${lab}">${list.map((e,i)=>e[1]===sec?`<option value="${i}">${nm(e)} (${TEAM[MODELS[e[0]].owner].name.split(" ")[0]})</option>`:"").join("")}</optgroup>`).join("");
  const draw=()=>{const k=OV.k,e0=list[OV.sel],m0=MODELS[e0[0]],me0=MET[e0[2]||m0.met],tm=TEAM[m0.owner];
    $("ov-who").innerHTML=`<span class="dot" style="background:${C(tm.c)}"></span>${tm.name}`;
    $("ov-card").innerHTML=`<div class="tiles"><div class="tile"><span class="k">Word ID accuracy</span><span class="v">${f3(me0.wid.acc)}</span></div><div class="tile"><span class="k">Word ID PR-AUC</span><span class="v">${f3(me0.wid.pr)}</span></div><div class="tile"><span class="k">Word Attack accuracy</span><span class="v">${f3(me0.wda.acc)}</span></div><div class="tile"><span class="k">Word Attack PR-AUC</span><span class="v">${f3(me0.wda.pr)}</span></div>
      <a class="tile" href="#${e0[1]}-${e0[0]}" style="text-decoration:none;color:var(--navy);align-content:center"><span class="k">${m0.fam}</span><span style="font-weight:700">Open ${nm(e0)} →</span></a></div>`;
  };
  sel.addEventListener("change",()=>{OV.sel=+sel.value;draw()});
  draw()}

/* ---------- dataset ---------- */
function dataset(){
  const body=$("ds-body");
  const draw=t=>{parkWidgets();
    if(t==="features"){const SIMPLE={RMwidRS:"Reading real words",RMwdaRS:"Sounding out made-up words",NWFcls:"Letter sounds per minute",NWFwrc:"Made-up words read per minute",ORFwc:"Words read correctly per minute",SAwrS:"SAT word reading score",SAsrS:"SAT sentence reading score",SAtoS:"SAT total reading score",
        Gender:"Boy or girl",Tx:"Got the reading program (1) or is in the control group (0)",Age1b:"Age in months",Tier2_N:"How many struggling readers in the class",grp_rate:"Small-group teaching rating",rcmistot:"How well the class is managed",gnrl_fid:"How closely the teacher followed the program",TKPctCrct:"Teacher's reading knowledge score"};
      const G=[["r","8 Reading tests","How well the child reads in the fall","--a1"],["s","3 About the student","Who the child is","--a3"],["c","5 About the classroom","The teacher and the class","--a2"]];
      body.innerHTML=`<div class="grid3">${G.map(([g,ttl,sub,c])=>`<div class="panel" style="border-top:4px solid var(${c})"><div><h3>${ttl}</h3><p class="note">${sub}</p></div>
        <ul class="pts" style="list-style:none;padding:0;gap:10px">${F.filter(f=>META[f][2]===g).map(f=>`<li><b>${META[f][0]}</b> <span class="mono" style="color:var(--muted);font-size:12px">${f}</span><br><span style="color:var(--muted);font-size:14px">${SIMPLE[f]}</span></li>`).join("")}</ul></div>`).join("")}</div>
      <p class="note">All 16 are measured at the start of the year, before the outcome, so the model never sees the answer.</p>`}
    else if(t==="corr"){body.innerHTML="";body.appendChild($("w-cov"));cvDraw()}
    else if(t==="tsne"){body.innerHTML="";body.appendChild($("w-tsne"));tsDraw()}
    else{const v=D.vif.slice().sort((a,b)=>b.VIF-a.VIF);body.innerHTML=`<div class="panel"><h3>Variance inflation factor (VIF)</h3>${bars(v.map(r=>({name:`${META[r.feature][0]} <span class="mono" style="color:var(--muted);font-size:11px">${r.feature}</span>`,vals:[r.VIF],colors:[r.VIF>5?C("--low"):C("--navy")]})),[{name:"VIF"}],{min:0,max:5,fmt:v=>v.toFixed(2),ref:5,maxLabel:"5 = concern"})}
      <p class="note">VIF measures how well a feature is predicted by the other 15. Every feature is below 3.5 (well under the usual 5 to 10 threshold), so linear-model coefficients can be read safely.</p></div>`}};
  const s=$("ds-sel");s.addEventListener("change",()=>draw(s.value));window.__dsDraw=()=>draw(s.value);draw("features")}

/* ---------- table 1 ---------- */
function table1(){const st={s:"school",m:"acc"};const names={LogisticRegression:"Logistic Regression",XGBoost:"XGBoost",MLP_zero:"MLP (Zeros)",MLP_mean:"MLP (Mean)",MLP_indicator:"MLP (Indicator)",MaskMLP:"MaskMLP"};
  const order=["LogisticRegression","XGBoost","MLP_zero","MLP_mean","MLP_indicator","MaskMLP"];
  const draw=()=>{const s=[{name:"Paper",color:C("--p")},{name:"Ours",color:C("--a3")}];
    $("t1-chart").innerHTML=["RMwidRS_target","RMwdaRS_target"].map(t=>`<div><div class="lbl" style="margin-bottom:6px">${t.startsWith("RMwid")?"Word Identification":"Word Attack"}</div>${bars(order.map(m=>{const r=D.table1.find(x=>x.split===st.s&&x.target===t&&x.model===m);
      return {name:names[m],vals:st.m==="acc"?[r.pa,r.oa]:[r.pauc,r.oba]}}),s,{min:.45,max:.72})}</div>`).join("")};
  segBind("t1-split",v=>{st.s=v;draw()});segBind("t1-metric",v=>{st.m=v;draw()});draw()}

/* ---------- predictor ---------- */
const PS={};const READING=["NWFcls","NWFwrc","ORFwc","SAwrS","SAsrS","SAtoS","RMwidRS","RMwdaRS"];
const STEP={grp_rate:.01,rcmistot:.01,gnrl_fid:.01,TKPctCrct:.1};const step=k=>STEP[k]||1;
const fmtv=(k,v)=>{const s=step(k);return s>=1?String(Math.round(v)):s>=.1?v.toFixed(1):v.toFixed(2)};
const snap=(k,v)=>Math.round(v/step(k))*step(k);
const SCR_KEY=["RMwidRS","RMwdaRS","Tx"];
function predBuild(){const root=$("inputs");
  const tg=document.createElement("button");tg.id="scr-all";tg.textContent="Show all 16 features";tg.style.justifySelf="start";
  tg.onclick=()=>{const on=root.classList.toggle("all");tg.textContent=on?"Show key features only":"Show all 16 features"};
  for(const [g,title] of [["r","Reading tests (fall)"],["s","About the student"],["c","About the classroom"]]){
    const sec=document.createElement("div");sec.className="pgroup"+(F.some(k=>META[k][2]===g&&SCR_KEY.includes(k))?"":" nonkey");sec.innerHTML=`<h4>${title}</h4>`;
    for(const k of F.filter(k=>META[k][2]===g)){const i=F.indexOf(k),d=document.createElement("div");
      if(k==="Gender"||k==="Tx"){const o=k==="Tx"?["Control (Tx = 0)","Intervention (Tx = 1)"]:["0","1"];d.className="f1 toggle";
        d.innerHTML=`<div class="name">${META[k][0]}<span class="code">${k}</span></div><div class="seg">${o.map((x,v)=>`<button data-k="${k}" data-v="${v}">${x}</button>`).join("")}</div>${k==="Tx"?`<div class="hint" style="grid-column:1/-1;display:block;font-family:inherit;font-size:13px;line-height:1.5"><b>Tx = 0, Control:</b> normal first-grade reading lessons.<br><b>Tx = 1, Intervention:</b> the study's extra ECRI reading program (Enhanced Core Reading Instruction).</div>`:""}`}
      else{d.className="f1";d.innerHTML=`<label class="name" for="in-${k}">${META[k][0]}<span class="code">${k}</span></label><div class="val" id="v-${k}"></div>
        <input type="range" id="in-${k}" data-k="${k}" min="${snap(k,P.min[i])}" max="${snap(k,P.max[i])}" step="${step(k)}">
        <div class="hint"><span>${fmtv(k,P.min[i])}</span><span>typical ${fmtv(k,P.median[i])}</span><span>${fmtv(k,P.max[i])}</span></div>`}
      if(!SCR_KEY.includes(k))d.classList.add("nonkey");sec.appendChild(d)}
    root.appendChild(sec)}
  root.addEventListener("input",e=>{const k=e.target.dataset.k;if(k){PS[k]=+e.target.value;SCR.real=null;predRender()}});
  root.addEventListener("click",e=>{const b=e.target.closest("button[data-k]");if(b){PS[b.dataset.k]=+b.dataset.v;if(b.dataset.k!=="Tx")SCR.real=null;predRender()}});
  $("scr-auto").onclick=scrAuto;
  segBind("presets",preset);segBind("scr-eng",v=>{SCR.e=v;predRender()});preset("typ")}
function preset(p){SCR.real=null;
  if(p==="real"){const i=Math.floor(Math.random()*REAL.length),r=REAL[i];F.forEach((k,j)=>PS[k]=snap(k,SCR_KEY.includes(k)?r[j]:P.median[j]));SCR.real={n:i+1,y:{RMwidRS:r[16],RMwdaRS:r[17]},tx:r[1]};predRender();return}
  F.forEach((k,i)=>PS[k]=snap(k,P.median[i]));if(p!=="typ")["RMwidRS","RMwdaRS"].forEach(k=>PS[k]=snap(k,(p==="low"?P.p10:P.p90)[F.indexOf(k)]));PS.Tx=0;predRender()}
function scrAuto(){const b=$("scr-auto");if(SCR.timer){clearInterval(SCR.timer);SCR.timer=null;b.textContent="Auto-play";return}
  const steps=[["typ","xgb",0],["low","xgb",0],["low","xgb",1],["high","xgb",0],["real","xgb",null],["same","lr",null],["same","mlp",null],["real","rf",null]];let i=0;
  const go=()=>{if(!$("w-pred").offsetParent||i>=steps.length){clearInterval(SCR.timer);SCR.timer=null;b.textContent="Auto-play";return}
    const [p,e,tx]=steps[i++];if(p!=="same"){$("presets").querySelectorAll("button").forEach(x=>x.classList.toggle("on",x.dataset.p===p));preset(p)}
    if(tx!==null)PS.Tx=tx;SCR.e=e;predRender()};
  b.textContent="Stop";go();SCR.timer=setInterval(go,3500)}
function scrTree(t,x){const [L,R,f,th,p]=t;let n=0;while(L[n]!==-1){n=x[f[n]]<=th[n]?L[n]:R[n]}return p[n]}
function scrXgbTree(nd,x){while(nd.length===4){nd=Math.fround(x[nd[0]])<Math.fround(nd[1])?nd[2]:nd[3]}return nd[0]}
const SCR_PRED={
  dt:(m,x)=>scrTree(m.dt,x),
  rf:(m,x)=>m.rf.reduce((a,t)=>a+scrTree(t,x),0)/m.rf.length,
  xgb:(m,x)=>{const z=m.xgb.trees.reduce((a,t)=>a+scrXgbTree(t,x),m.xgb.base);return 1/(1+Math.exp(-z))},
  mlp:(m,x)=>{let h=x.map((v,i)=>m.mlp.rng[i]?(v-m.mlp.min[i])/m.mlp.rng[i]:0);
    m.mlp.W.forEach((W,l)=>{const o=m.mlp.b[l].map((b,j)=>b+h.reduce((a,v,i)=>a+v*W[i][j],0));h=l<m.mlp.W.length-1?o.map(v=>Math.max(0,v)):o});
    return 1/(1+Math.exp(-h[0]))}};

function predRender(){
  F.forEach(k=>{const e=$("in-"+k);if(e){e.value=PS[k];$("v-"+k).textContent=fmtv(k,PS[k])}else document.querySelectorAll(`#inputs [data-k="${k}"]`).forEach(b=>b.classList.toggle("on",+b.dataset.v===PS[k]))});
  const e=SCR.e,x=F.map(k=>PS[k]);
  document.querySelectorAll("#scr-eng button").forEach(b=>b.classList.toggle("on",b.dataset.v===e));
  $("scr-engname").textContent=SCR_N[e]+(e==="xgb"?" · best PR-AUC 0.712":"");
  const T=[["RMwidRS","Word Identification"],["RMwdaRS","Word Attack (phonics)"]];
  const out=T.map(([t])=>scrScore(e,t,x));
  let status;
  if(e==="linr"){const n=out.filter(o=>o.hi).length;status=n===2?0:n===1?1:2}
  else{const a=(out[0].p+out[1].p)/2;status=a>=0.6?0:a>=0.45?1:2}
  const ST=[["ok","On track","Likely to grow faster than a typical control-group student on both skills."],
    ["warn","Needs monitoring","Borderline reader: close to the growth bar on at least one skill. Worth regular check-ins."],
    ["bad","At risk","Likely to grow less than a typical student on both skills. A good candidate for extra support."]][status];
  $("scr-status").className="pill "+(status===0?"yes":status===1?"mid":"no");$("scr-status").textContent=ST[1];
  $("scr-sum").textContent=ST[2];
  T.forEach(([t,name],i)=>{const o=out[i];$("ring-"+t).innerHTML=scrRing(name,o,e)});
  // why: change one feature at a time back to the typical (median) value
  const base=scrAgg(e,x),why=F.map((k,i)=>{const x2=x.slice();x2[i]=snap(k,P.median[i]);return [k,i,base-scrAgg(e,x2)]}).filter(w=>SCR_KEY.includes(w[0])&&Math.abs(w[2])>(e==="linr"?0.05:0.004)).sort((a,b)=>Math.abs(b[2])-Math.abs(a[2])).slice(0,3);
  $("scr-why").innerHTML=why.length?`<ul class="pts" style="font-size:14px">${why.map(([k,i,d])=>`<li><b>${META[k][0]}</b> is ${fmtv(k,PS[k])} (typical ${fmtv(k,P.median[i])}): pushes toward <b style="color:var(${d>0?"--good":"--low"})">${d>0?"higher":"lower"} growth</b> (${d>0?"+":"−"}${e==="linr"?Math.abs(d).toFixed(1)+" points of predicted gain":(Math.abs(d)*100).toFixed(0)+" points of probability"})</li>`).join("")}</ul>`
    :`<p style="margin:0;font-size:14px">This student is close to typical on every feature, so the prediction is close to the average student's.</p>`;
  $("scr-why-note").textContent=`Each line: how the prediction moves when that one value is set back to the typical student's value, everything else kept. Works the same way for every model.`;
  const tx=PS.Tx===1;
  { // one-sentence summary built from the computed drivers above
    const dir=status===2?-1:1,pick=why.filter(w=>Math.sign(w[2])===dir&&w[0]!=="Tx").slice(0,2);
    const nm=([k,i])=>{const r=READING.includes(k),up=PS[k]>=P.median[i];return r?(up?"strong":"weak")+" fall "+META[k][0]:META[k][0][0].toLowerCase()+META[k][0].slice(1)+(up?" (high)":" (low)")};
    let s=pick.length?pick.map(nm).join(" and "):"";
    s=s?s[0].toUpperCase()+s.slice(1):"Values close to the typical student";
    const x0=x.slice();x0[1]=0;const txd=tx?scrAgg(e,x)-scrAgg(e,x0):0;
    const txt=tx&&(status===1?true:Math.sign(txd)===dir)&&Math.abs(txd)>(e==="linr"?0.05:0.004)?", combined with the ECRI reading intervention,":"";
    const room=status===0&&pick.some(([k,i])=>READING.includes(k)&&PS[k]<P.median[i])?" (students who start lower have more room to grow)":"";
    const ceil=status===2&&pick.some(([k,i])=>READING.includes(k)&&PS[k]>=P.median[i])?" (students who already score high have less room to grow)":"";
    const verb=pick.length>1||!pick.length?"are":"is";
    $("scr-why-sum").innerHTML=status===2?`${s}${txt} ${verb} pulling this student toward <b style="color:var(--low)">lower growth</b>${ceil}.`
      :status===1?`${s}${txt} ${verb} keeping this student close to the growth bar: it could go either way.`
      :`${s}${txt} ${verb} giving this student a solid boost toward <b style="color:var(--good)">high growth</b>${room}.`;
  }
  const act0=status===2?(tx?"Already in the intervention: check progress more often (for example, a mid-year DIBELS check) and consider extra one-to-one practice."
      :"Consider small-group reading support such as the ECRI intervention. In this study, intervention students gained more on average (Word ID +28.7 vs +27.1 points; Word Attack +13.6 vs +11.1).")
    :status===1?(tx?"Keep the intervention going and re-check reading scores mid-year to catch any slip early."
      :"Re-check reading scores mid-year. If they stall, consider small-group support; intervention students gained more on average in this study.")
    :(tx?"This student is on track to grow well. Keep the intervention going, continue daily classroom reading":"This student is on track to grow well. Continue normal daily classroom reading")+" and do a quick 1-minute check-up (for example, DIBELS oral reading fluency) every 2 weeks to make sure they stay on track.";
  const act=act0, head=status===2?"Add extra support":status===1?"Monitor closely":tx?"Keep up the good work in the intervention":"Keep up the good work in the standard reading class";
  const ac=$("scr-act");ac.innerHTML=`<b>${head}:</b> ${act}`;
  ac.style.background=`var(${status===2?"--lowbg":status===1?"--bg":"--goodbg"})`;
  // all-models table (Try a student page)
  if($("allm")){ const AM=[["xgb","txgb"],["rf","rf"],["lr","lr"],["linr","linr"],["dt","dt"],["mlp","mlpz"]];
    const stOf=(m,os)=>{if(m==="linr"){const n=os.filter(o=>o.hi).length;return n===2?0:n===1?1:2}const a=(os[0].p+os[1].p)/2;return a>=0.6?0:a>=0.45?1:2};
    const cell=(m,o)=>m==="linr"?`+${o.g.toFixed(1)} pts <span class="pill ${o.hi?"yes":"no"}">${o.hi?"high":"lower"}</span>`:`${Math.round(o.p*100)}% <span class="pill ${o.hi?"yes":"no"}">${o.hi?"high":"lower"}</span>`;
    const SN=[["yes","On track"],["mid","Needs monitoring"],["no","At risk"]];
    $("allm").innerHTML=`<thead><tr><th>Model</th><th>Word ID</th><th>Word Attack</th><th>Overall</th><th>Accuracy on new schools<br><small>Word ID / Word Attack</small></th></tr></thead><tbody>`+
      AM.map(([m,mk])=>{const os=T.map(([t])=>scrScore(m,t,x)),s=SN[stOf(m,os)],me=MET[mk];
        return `<tr data-m="${m}" style="cursor:pointer${m===e?";background:var(--bg);font-weight:600":""}"><td>${SCR_N[m]}</td><td>${cell(m,os[0])}</td><td>${cell(m,os[1])}</td><td><span class="pill ${s[0]}">${s[1]}</span></td><td class="mono">${f3(me.wid.acc)} / ${f3(me.wda.acc)}</td></tr>`}).join("")+`</tbody>`;
    $("allm").onclick=ev=>{const r=ev.target.closest("tr[data-m]");if(r){SCR.e=r.dataset.m;predRender()}};
  }
  // what-if: flip only the intervention flag, same model
  const xs=[0,1].map(v=>{const x2=x.slice();x2[1]=v;return x2});
  $("scr-whatif").innerHTML=`<div style="display:grid;gap:6px;font-size:14px">${T.map(([t,name])=>{const a=scrScore(e,t,xs[0]),b=scrScore(e,t,xs[1]);
    const fa=e==="linr"?o=>"+"+o.g.toFixed(1)+" pts":o=>Math.round(o.p*100)+"%",d=e==="linr"?(b.g-a.g):(b.p-a.p)*100;
    return `<div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap"><span>${name}</span><span class="mono">Control ${fa(a)} → Intervention ${fa(b)} <b style="color:var(${d>=0?"--good":"--low"})">(${d>=0?"+":"−"}${Math.abs(d).toFixed(e==="linr"?1:0)}${e==="linr"?"":" pts"})</b></span></div>`}).join("")}</div>
    <p class="note" style="margin:6px 0 0">Computed by the selected model, changing only the intervention flag. The model's answer depends on its fit, so it can differ between models. In the study itself, intervention students gained more on average: Word ID +28.7 vs +27.1 points, Word Attack +13.6 vs +11.1.</p>`;
  // real student outcome
  const rc=$("scr-real-card");rc.hidden=!SCR.real;
  if(SCR.real){const R2=SCR.real;$("scr-real").innerHTML=`<p style="margin:0 0 6px;font-size:14px">Anonymized record ${R2.n} of the 706 students${PS.Tx!==R2.tx?" (intervention flag changed from the real one)":""}.</p>`+T.map(([t,name],i)=>{const act=R2.y[t],pred=out[i].hi?1:0,ok=act===pred;
    return `<div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;font-size:14px;padding:4px 0;border-top:1px solid var(--line)"><span>${name}: actually <b>${act?"high growth":"lower growth"}</b></span><span class="pill ${ok?"yes":"no"}">model ${ok?"right":"wrong"}</span></div>`}).join("")+
    `<p class="note" style="margin:6px 0 0">Uses this student's real Word ID, Word Attack and reading program; the other inputs are set to typical values.</p>`}
}
const SCR={e:"xgb"};
const SCR_N={svm:"SVM (tuned)",xgb:"Tuned XGBoost",rf:"Random Forest",lr:"Logistic Regression",linr:"Linear Regression",dt:"Decision Tree",mlp:"3-layer MLP"};
function scrScore(e,t,x){
  if(e==="svm"){const d=svmDec(t,x);return {d,hi:d>0}}
  if(e==="lr"||e==="linr"){const m=P.models[t],z=x.map((v,i)=>(v-P.mean[i])/P.scale[i]);
    const p=1/(1+Math.exp(-(m.logit_b+z.reduce((a,v,i)=>a+v*m.logit_coef[i],0))));const g=m.lin_b+z.reduce((a,v,i)=>a+v*m.lin_coef[i],0);
    return e==="lr"?{p,hi:p>=.5}:{g,bar:m.bar,hi:g>m.bar}}
  const p=SCR_PRED[e](SCRM.models[t],x);return {p,hi:p>=.5}}
function scrAgg(e,x){const a=scrScore(e,"RMwidRS",x),b=scrScore(e,"RMwdaRS",x);return e==="linr"?((a.g-a.bar)+(b.g-b.bar))/2:(a.p+b.p)/2}
function scrRing(name,o,e){const R=46,Cc=2*Math.PI*R;let frac,big,sub;
  if(e==="linr"){frac=Math.max(0,Math.min(1,o.g/(2*o.bar)));big=(o.g>=0?"+":"")+o.g.toFixed(1);sub=`points · bar ${o.bar.toFixed(1)}`}
  else{frac=o.p;big=Math.round(o.p*100)+"%";sub="probability"}
  const col=o.hi?"var(--good)":"var(--low)";
  return `<div class="ring"><div class="ring-t">${name}</div><svg viewBox="0 0 120 120" role="img" aria-label="${name}: ${big}"><circle cx="60" cy="60" r="${R}" fill="none" style="stroke:var(--track)" stroke-width="11"/>
    <circle cx="60" cy="60" r="${R}" fill="none" style="stroke:${col}" stroke-width="11" stroke-linecap="round" stroke-dasharray="${(frac*Cc).toFixed(1)} ${Cc.toFixed(1)}" transform="rotate(-90 60 60)"/>
    <line x1="60" y1="${60-R-8}" x2="60" y2="${60-R+8}" style="stroke:var(--ink)" stroke-width="1.5" opacity=".5" transform="rotate(${e==="linr"?180:180} 60 60)"/>
    <text x="60" y="60" text-anchor="middle" style="fill:var(--ink);font:600 22px var(--mono)">${big}</text><text x="60" y="78" text-anchor="middle" style="fill:var(--muted);font-size:10px">${sub}</text></svg>
    <span class="pill ${o.hi?"yes":"no"}">${o.hi?"Class 1: high growth":"Class 0: lower growth"}</span></div>`}
function screenerPanel(){return `<div class="panel"><h3>Try it: student screener <small>change a student's fall values, pick a model, see the prediction</small></h3><div id="mount-pred"></div></div>`}
function scrMount(e){mount("w-pred","mount-pred");SCR.e=e;predRender()}

/* ---------- tree explorer ---------- */
const DT={t:"RMwidRS",leaf:"1",d:3,lv:4};
function dtBuild(){segBind("dt-target",v=>{DT.t=v;dtDraw()});segBind("dt-leaf",v=>{DT.leaf=v;dtDraw()});
  $("dt-depth").addEventListener("input",e=>{DT.d=+e.target.value;dtDraw()});$("dt-levels").addEventListener("input",e=>{DT.lv=+e.target.value;dtDraw()})}
function dtDraw(){const R=T.data[DT.t+"|"+DT.leaf],r=R[DT.d-1],gap=r.tr-r.te;
  $("dt-depth-v").textContent=DT.d===21?"unlimited":DT.d;$("dt-levels-v").textContent=DT.lv;
  let cls,h,msg;if(gap>.10){cls="bad";h="Overfitting";msg=`Train is ${(gap*100).toFixed(0)} points above test: the tree memorizes training schools.`}
  else if(gap>.05){cls="warn";h="Starting to overfit";msg=`A ${(gap*100).toFixed(1)}-point gap is opening.`}
  else if(r.ad<=1){cls="warn";h="Very simple";msg="One split only."}else{cls="ok";h="Healthy fit";msg=`Train and test within ${(gap*100).toFixed(1)} points.`}
  $("dt-status").className="status "+cls;$("dt-status").innerHTML=`<span class="lbl">Model health</span><span class="s">${h}</span><p>${msg}</p>`;
  $("dt-tiles").innerHTML=[["Train acc",r.tr.toFixed(3)],["Test acc",r.te.toFixed(3)],["Gap",gap.toFixed(3),gap>.1],["ROC AUC",r.roc.toFixed(3)],["PR-AUC",r.pr.toFixed(3)],["Real depth",r.ad],["Leaves",r.lv]]
    .map(([k,v,b])=>`<div class="tile"><span class="k">${k}</span><span class="v${b?" bad":""}">${v}</span></div>`).join("");
  // chart
  const svg=$("dt-chart");svg.textContent="";const W=760,H=260,L=48,Rp=16,Tp=14,Bm=36,X=i=>L+i*(W-L-Rp)/20,Y=v=>Tp+(1-v)/.55*(H-Tp-Bm);
  R.forEach((q,i)=>{if(q.tr-q.te>.1)svg.appendChild(el("rect",{x:X(i)-(W-L-Rp)/40,y:Tp,width:(W-L-Rp)/20,height:H-Tp-Bm,fill:css("--lowbg")}))});
  for(let v=.5;v<=1.001;v+=.1){svg.appendChild(el("line",{x1:L,x2:W-Rp,y1:Y(v),y2:Y(v),stroke:css("--line")}));svg.appendChild(el("text",{x:L-8,y:Y(v)+4,"text-anchor":"end","font-size":11,fill:css("--muted"),"font-family":"IBM Plex Mono,monospace"},v.toFixed(1)))}
  [1,3,5,8,10,15,20,21].forEach(d=>svg.appendChild(el("text",{x:X(d-1),y:H-Bm+18,"text-anchor":"middle","font-size":11,fill:css("--muted"),"font-family":"IBM Plex Mono,monospace"},d===21?"unl.":d)));
  svg.appendChild(el("text",{x:(L+W)/2,y:H-4,"text-anchor":"middle","font-size":12,fill:css("--muted")},"max_depth"));
  svg.appendChild(el("line",{x1:X(DT.d-1),x2:X(DT.d-1),y1:Tp,y2:H-Bm,stroke:css("--ink"),"stroke-dasharray":"4 3"}));
  [["tr","--navy"],["te","--gold"]].forEach(([k,c])=>{const col=css(c);svg.appendChild(el("polyline",{points:R.map((q,i)=>X(i)+","+Y(q[k])).join(" "),fill:"none",stroke:col,"stroke-width":2.5}));
    R.forEach((q,i)=>svg.appendChild(el("circle",{cx:X(i),cy:Y(q[k]),r:i===DT.d-1?6:3,fill:col,stroke:i===DT.d-1?css("--surface"):"none","stroke-width":2})))});
  // tree
  const ts=$("dt-tree");ts.textContent="";const BW=132,BH=62,GX=12,GY=46,hi=css("--navy"),lo=css("--low"),surf=css("--surface"),ink=css("--ink"),mut=css("--muted");
  let li=0,mxl=0;const items=[];
  (function lay(nd,lv){mxl=Math.max(mxl,lv);const kids=(nd.c&&lv<DT.lv-1)?nd.c:null;
    if(kids){const a=lay(kids[0],lv+1),b=lay(kids[1],lv+1),x=(a.x+b.x)/2;items.push({nd,lv,x,kids:[a,b]});return{x,lv}}
    const x=li++*(BW+GX)+BW/2;items.push({nd,lv,x,kids:null,hid:!!(nd.c||nd.more)});return{x,lv}})(r.tree,0);
  const W2=Math.max(li*(BW+GX)-GX,BW)+20,H2=(mxl+1)*(BH+GY)-GY+20;ts.setAttribute("width",W2);ts.setAttribute("height",H2);ts.setAttribute("viewBox",`-10 -10 ${W2} ${H2}`);
  const Yc=l=>l*(BH+GY);
  items.forEach(it=>{if(it.kids)it.kids.forEach((k,j)=>{ts.appendChild(el("line",{x1:it.x,y1:Yc(it.lv)+BH,x2:k.x,y2:Yc(k.lv),stroke:mut}));
    if(it.lv===0)ts.appendChild(el("text",{x:(it.x+k.x)/2+(j?14:-14),y:Yc(0)+BH+GY/2,"text-anchor":"middle","font-size":11,fill:mut},j?"False":"True"))})});
  items.forEach(({nd,lv,x,hid})=>{const [n0,n1]=nd.v,p1=n1/nd.n,maj=p1>=.5,pur=Math.abs(p1-.5)*2;
    const rc=el("rect",{x:x-BW/2,y:Yc(lv),width:BW,height:BH,rx:7,stroke:hid?mut:ink,"stroke-dasharray":hid?"4 3":"none"});rc.style.fill=`color-mix(in srgb, ${maj?hi:lo} ${Math.round(12+pur*58)}%, ${surf})`;ts.appendChild(rc);
    const tx=(y,s,o={})=>ts.appendChild(el("text",Object.assign({x,y:Yc(lv)+y,"text-anchor":"middle","font-size":12,fill:ink,"font-family":"IBM Plex Mono,monospace"},o),s));
    if(nd.f!=null&&!hid){tx(16,`${T.features[nd.f]} ≤ ${+nd.t.toFixed(2)}`,{"font-weight":600});tx(32,`n=${nd.n} [${n0} | ${n1}]`);tx(48,maj?"high growth":"low growth",{"font-family":"inherit"})}
    else if(hid){const m=nd.more;tx(16,`n=${nd.n} [${n0} | ${n1}]`);tx(32,m?`+${m[0]} nodes hidden`:"deeper branches hidden",{"font-family":"inherit"});tx(48,m?`${m[1]} leaves below`:"raise Show levels",{"font-family":"inherit",fill:mut})}
    else{tx(20,`leaf · n=${nd.n}`);tx(36,`[${n0} | ${n1}]`);tx(52,maj?"high growth":"low growth",{"font-family":"inherit","font-weight":600})}});
  $("dt-tree-cap").textContent=`depth ${r.ad}, ${r.lv} leaves · [low | high]`;
  const [tn,fp,fn,tp]=r.cm,tot=tn+fp+fn+tp,c=(v,ok,l)=>`<div class="c ${ok?"ok":"no"}">${v}<small>${l} · ${(v/tot*100).toFixed(0)}%</small></div>`;
  void `<span></span><span class="h">Predicted low</span><span class="h">Predicted high</span><span class="rh">Actual low</span>${c(tn,1,"correct")}${c(fp,0,"false alarm")}<span class="rh">Actual high</span>${c(fn,0,"missed")}${c(tp,1,"correct")}`;
  const top=r.imp.map((v,i)=>[i,v]).filter(a=>a[1]>0).sort((a,b)=>b[1]-a[1]).slice(0,8),mi=Math.max(...top.map(a=>a[1]),.001);
  $("dt-imp").outerHTML=`<div class="bc" id="dt-imp">${top.length?bars(top.map(([i,v])=>({name:META[T.features[i]][0],vals:[v]})),[{name:"importance"}],{min:0,max:mi,axis:false,fmt:v=>v.toFixed(2)}):"<p class='note'>No splits.</p>"}<p class="note">${top.length} of 16 features used.</p></div>`}

/* ---------- t-SNE ---------- */
const TS={by:"RMwidRS",p:"30"};
function tsBuild(){segBind("ts-by",v=>{TS.by=v;tsDraw()});segBind("ts-p",v=>{TS.p=v;tsDraw()})}
function tsDraw(){const svg=$("ts-plot");svg.textContent="";const E=S.emb[TS.p],lab=S.lab[TS.by];
  const N={RMwidRS:["Word Identification","low growth","high growth"],RMwdaRS:["Word Attack","low growth","high growth"],Tx:["Intervention group (Tx)","control","intervention"]}[TS.by];
  const c0=css("--c0"),c1=css("--c1"),pad=16,W=600,H=420,n0=lab.filter(v=>!v).length;
  for(let i=0;i<lab.length;i++)svg.appendChild(el("circle",{cx:pad+E[2*i]*(W-2*pad),cy:H-pad-E[2*i+1]*(H-2*pad),r:3.6,fill:lab[i]?c1:c0,"fill-opacity":.78}));
  $("ts-title").textContent=`${N[0]} · perplexity ${TS.p}`;
  $("ts-legend").innerHTML=`<span><i style="background:var(--c0);border-radius:50%"></i>${N[1]} (${n0})</span><span><i style="background:var(--c1);border-radius:50%"></i>${N[2]} (${lab.length-n0})</span>`;
  const [same,ch]=S.agree[TS.by],bar=(l,v,c)=>`<div class="ag"><div class="r"><span>${l}</span><span class="mono">${(v*100).toFixed(1)}%</span></div><div class="bb"><i style="width:${v*100}%;background:${c}"></i></div></div>`;
  $("ts-agree").innerHTML=bar("Same label among 10 neighbors",same,"var(--navy)")+bar("Expected by chance",ch,"var(--muted)");
  const lift=same-ch,v=$("ts-verdict");
  if(lift>.2){v.className="status ok";v.innerHTML=`<span class="s">Clear separation</span><p>+${(lift*100).toFixed(0)} points over chance. Tx is tied to school and classroom features.</p>`}
  else{v.className="status bad";v.innerHTML=`<span class="s">Mixed together</span><p>Only +${(lift*100).toFixed(1)} points over chance, at every perplexity. This is why every model tops out near 0.6 to 0.7 ROC AUC.</p>`}}

/* ---------- covariance ---------- */
const CVS={mode:"corr",num:"1",sel:null};
function cvBuild(){segBind("cv-mode",v=>{CVS.mode=v;cvDraw()});segBind("cv-num",v=>{CVS.num=v;cvDraw()})}
const n2=v=>Math.abs(v)>=100?v.toFixed(0):Math.abs(v)>=10?v.toFixed(1):v.toFixed(2);
function cvPick(i,j){const r=CV.corr[i*16+j];$("cv-pick").innerHTML=`<b>${META[F[i]][0]}</b> × <b>${META[F[j]][0]}</b><br><span class="mono">${F[i]} × ${F[j]}</span><br>`+
  (i===j?`Variance: <b class="mono">${n2(CV.cov[i*16+j])}</b>`:`Covariance <b class="mono">${n2(CV.cov[i*16+j])}</b> · correlation <b class="mono">${r.toFixed(2)}</b><br>${Math.abs(r)>=.5?"Strong":Math.abs(r)>=.3?"Moderate":"Weak"} ${r>=0?"positive: rise together":"negative: one rises as the other falls"}.`)}
function cvDraw(){const svg=$("cv-plot");svg.textContent="";const M=CV[CVS.mode],N=16,Cc=34,L=86,Tp=86,W=L+N*Cc+48,H=Tp+N*Cc+4;svg.setAttribute("viewBox",`0 0 ${W} ${H}`);
  const pos=css("--navy"),neg=css("--low"),surf=css("--surface"),ink=css("--ink"),mx=Math.max(...M.map(Math.abs));
  const mag=v=>CVS.mode==="corr"?Math.min(1,Math.abs(v)):Math.log1p(Math.abs(v))/Math.log1p(mx);
  F.forEach((f,i)=>{svg.appendChild(el("text",{x:L-6,y:Tp+i*Cc+Cc/2+4,"text-anchor":"end","font-size":11,fill:ink,"font-family":"IBM Plex Mono,monospace"},f));
    svg.appendChild(el("text",{x:L+i*Cc+Cc/2+4,y:Tp-6,"font-size":11,fill:ink,"font-family":"IBM Plex Mono,monospace",transform:`rotate(-55 ${L+i*Cc+Cc/2+4} ${Tp-6})`},f))});
  for(let i=0;i<N;i++)for(let j=0;j<N;j++){const v=M[i*N+j],m=mag(v);
    const r=el("rect",{x:L+j*Cc,y:Tp+i*Cc,width:Cc-2,height:Cc-2,rx:3,class:"cell"+(CVS.sel&&CVS.sel[0]===i&&CVS.sel[1]===j?" sel":"")});
    r.style.fill=`color-mix(in srgb, ${v>=0?pos:neg} ${Math.round(m*85)}%, ${surf})`;r.appendChild(el("title",{},`${F[i]} × ${F[j]}: ${n2(v)}`));
    r.addEventListener("mouseenter",()=>cvPick(i,j));r.addEventListener("click",()=>{CVS.sel=[i,j];svg.querySelectorAll(".sel").forEach(e=>e.classList.remove("sel"));r.classList.add("sel");cvPick(i,j)});
    svg.appendChild(r);
    if(CVS.num==="1")svg.appendChild(el("text",{x:L+j*Cc+(Cc-2)/2,y:Tp+i*Cc+Cc/2+2,"text-anchor":"middle","font-size":CVS.mode==="corr"?9.5:8,fill:m>.55?surf:ink,"font-family":"IBM Plex Mono,monospace","pointer-events":"none"},
      CVS.mode==="corr"?(Math.abs(v)<.005?0:v).toFixed(2).replace(/^(-?)0\./,"$1."):n2(v)))}
  $("cv-title").textContent=CVS.mode==="corr"?"Correlation (−1 to +1)":"Covariance (raw units, log color)";
  $("cv-legend").innerHTML=`${CVS.mode==="corr"?"−1":"negative"}<span class="cvbar" style="background:linear-gradient(90deg,${neg},${surf},${pos})"></span>${CVS.mode==="corr"?"+1":"positive"}`;
  const pairs=[];for(let i=0;i<N;i++)for(let j=i+1;j<N;j++)pairs.push([i,j,CV.corr[i*N+j]]);pairs.sort((a,b)=>Math.abs(b[2])-Math.abs(a[2]));
  $("cv-top").outerHTML=`<div class="bc" id="cv-top">${bars(pairs.slice(0,8).map(([i,j,r])=>({name:`<span class="mono" style="font-size:12px">${F[i]} × ${F[j]}</span>`,vals:[Math.abs(r)],colors:[r>=0?C("--navy"):C("--low")]})),[{name:"|r|"}],{min:0,max:1,axis:false,fmt:v=>v.toFixed(2)})}<p class="note">Ranked by correlation, so units don't distort the order.</p></div>`;
  if(CVS.sel)cvPick(CVS.sel[0],CVS.sel[1])}

/* ---------- router ---------- */
const VIEWS=["dryrun","paper","t1"];
const NAV={h:location.hash||""};
function go(h){NAV.h=h;try{history.replaceState(null,"",h)}catch(e){}route();try{window.scrollTo(0,0)}catch(e){}}
document.addEventListener("click",e=>{const a=e.target.closest('a[href^="#"]');if(!a)return;e.preventDefault();go(a.getAttribute("href"))});
function route(){const cov=!NAV.h||NAV.h==="#start";$("cover").hidden=!cov;document.querySelector("header.band").hidden=cov;document.querySelector("main").hidden=cov;if(cov)return;
  const h=NAV.h.slice(1),[v0,...rest]=h.split("-"),v=VIEWS.includes(v0)?v0:"dryrun",sub=rest.join("-");
  VIEWS.forEach(x=>$("v-"+x).hidden=x!==v);$("v-dataset").hidden=true;$("v-extended").hidden=true;document.querySelectorAll("nav.main a").forEach(a=>a.classList.toggle("on",a.dataset.v===v));
  if(v==="paper"){const ok=sub&&MODELS[sub]&&(v==="paper"?PAPER[0][1].includes(sub):MODELS[sub].sec==="ext");showModel(v,ok?sub:cur[v])}
  else if(v==="dryrun"){}
  if(sub)window.scrollTo({top:0})}
predBuild();dtBuild();tsBuild();cvBuild();
function dryRender(){
  const wid=+$("dr-wid").value,wda=+$("dr-wda").value;
  const x=P.median.slice();x[F.indexOf("RMwidRS")]=wid;x[F.indexOf("RMwdaRS")]=wda;x[F.indexOf("Tx")]=0;
  const AM=[["xgb","txgb"],["rf","rf"],["lr","lr"],["linr","linr"],["dt","dt"],["svm","svm"],["mlp","mlpz"]];
  const ans=o=>o.hi?'<span class="dr-yes">Yes</span>':'<span class="dr-no">No</span>';
  const sw=wid>=P.p90[F.indexOf("RMwidRS")],sa=wda>=P.p90[F.indexOf("RMwdaRS")];
  const ww=wid<=P.p10[F.indexOf("RMwidRS")],wa=wda<=P.p10[F.indexOf("RMwdaRS")];
  const need=r=>[(!r.a.hi&&!sw)||ww?"Word ID":null,(!r.b.hi&&!sa)||wa?"Word Attack":null].filter(Boolean);
  const help=r=>{const n=need(r);return n.length===2?'<span class="dr-no">Yes, both skills</span>':n.length===1?`<span class="dr-no">Yes, ${n[0]}</span>`:'<span class="dr-yes">No</span>'};
  const det=(m,o)=>m==="linr"?`predicted gain ${o.g.toFixed(1)} vs average ${o.bar.toFixed(1)}`:`${Math.round(o.p*100)}% chance`;
  const rows=AM.map(([m,mk])=>{const a=scrScore(m,"RMwidRS",x),b=scrScore(m,"RMwdaRS",x),me=MET[mk];return {m,a,b,acc:(me.wid.acc+me.wda.acc)/2,aw:me.wid.acc,ab:me.wda.acc}});
  const best=rows.reduce((p,r)=>r.acc>p.acc?r:p);
  $("dr-tab").innerHTML=`<thead><tr><th>Model</th><th>Better in Word ID?</th><th>Better in Word Attack?</th><th>Needs extra help?</th></tr></thead><tbody>`+
    rows.slice().sort((p,q)=>q.acc-p.acc).map(r=>`<tr${r===best?' style="background:var(--goodbg);font-weight:600"':""}><td>${SCR_N[r.m]}${r===best?" ★":""}</td><td>${ans(r.a)}</td><td>${ans(r.b)}</td><td>${help(r)}</td></tr>`).join("")+`</tbody>`;
  const yes=[best.a.hi,best.b.hi].filter(Boolean).length;
  const verdict=yes===2?"will perform better in both skills":yes===0?"will not perform better in either skill":best.a.hi?"will perform better in Word Identification but not in Word Attack":"will perform better in Word Attack but not in Word Identification";
  $("dr-best").innerHTML=`<h3 style="margin:0 0 6px">Prediction: this student ${verdict}</h3><p style="margin:0 0 6px;font-size:16px"><b>Needs extra help?</b> ${(()=>{const n=need(best);const strong=(sw||sa)?" Already scoring in the top 10% on "+[sw?"Word ID":null,sa?"Word Attack":null].filter(Boolean).join(" and ")+", so lower growth there is expected (less room to grow), not a reason for help.":"";
      const weak=(ww||wa)?" Starts in the bottom 10% on "+[ww?"Word ID":null,wa?"Word Attack":null].filter(Boolean).join(" and ")+", so help is flagged even if growth is predicted to be high.":"";
      return (n.length===0?'<span class="dr-yes">No</span>, likely to do well with normal lessons.':'<span class="dr-no">Yes</span>, in '+n.join(" and ")+'.')+strong+weak})()}</p>
    <p style="margin:0;font-size:15px">From the best model, <b>${SCR_N[best.m]}</b>. ${rows.filter(r=>r.a.hi===best.a.hi&&r.b.hi===best.b.hi).length} of ${rows.length} models give the same answer.</p>`;
  $("dr-out").hidden=false}
$("dr-go").onclick=dryRender;["dr-wid","dr-wda"].forEach(id=>$(id).addEventListener("keydown",ev=>{if(ev.key==="Enter")dryRender()}));
overview();dataset();table1();rail("paper-rail",PAPER,"paper");rail("ext-rail",EXT,"extended");
window.addEventListener("hashchange",()=>{NAV.h=location.hash;route()});route();
const redraw=()=>route();
try{matchMedia("(prefers-color-scheme: dark)").addEventListener("change",redraw);new MutationObserver(redraw).observe(document.documentElement,{attributes:true,attributeFilter:["data-theme"]})}catch(e){}
})();
