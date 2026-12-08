/* Python 数据科学 — site runtime: markdown render, theme, progress. */
const STORE_KEY = "py2ds.progress.v1";
function getProgress(){ try{ return JSON.parse(localStorage.getItem(STORE_KEY)) || {}; }catch{ return {}; } }
function setDone(id, d){ const p=getProgress(); if(d)p[id]=true; else delete p[id]; try{localStorage.setItem(STORE_KEY, JSON.stringify(p));}catch{} }
function isDone(id){ return !!getProgress()[id]; }

function highlight(){
  if(window.hljs) document.querySelectorAll(".md pre code").forEach(b=>{ try{ hljs.highlightElement(b); }catch{} });
}

function setupCompletion(){
  const btn = document.getElementById("complete-btn");
  const id = document.body.dataset.page;
  if(btn && id){
    const refresh = ()=>{ const d = isDone(id); btn.classList.toggle("is-done", d);
      var en = document.documentElement.lang === "en";
      btn.textContent = d ? (en ? "✓ Completed (click to undo)" : "✓ 已完成 —— 点击取消") : (en ? "Mark lesson complete" : "标记本课完成"); };
    refresh();
    btn.addEventListener("click", ()=>{ setDone(id, !isDone(id)); refresh(); });
  }
  document.querySelectorAll(".toc-lesson[data-page]").forEach(li=>li.classList.toggle("done", isDone(li.dataset.page)));
}

function setupTheme(){
  const btn = document.querySelector(".theme-toggle");
  if(!btn) return;
  btn.addEventListener("click", ()=>{
    const next = document.documentElement.getAttribute("data-theme")==="dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try{ localStorage.setItem("lp.theme", next); }catch{}
  });
}

document.addEventListener("DOMContentLoaded", ()=>{ highlight(); setupCompletion(); setupTheme(); });
