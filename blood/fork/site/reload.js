let [code,style]=document.querySelector('meta[name="preview-build"]').content.split(":")
const key="home-preview-state"
const saved=sessionStorage.getItem(key)
if(saved){
  sessionStorage.removeItem(key)
  const {y,tabs}=JSON.parse(saved)
  requestAnimationFrame(()=>{
    for(const [id,label] of tabs){
      const tab=[...document.getElementById(id)?.querySelectorAll('[role=tab]')??[]].find(t=>t.textContent===label)
      if(tab?.getAttribute("aria-selected")==="false")tab.click()
    }
    document.fonts.ready.then(()=>requestAnimationFrame(()=>scrollTo(0,y)))
  })
}
async function check(){
  if(document.hidden)return
  try{
    const res=await fetch("./build.txt",{cache:"no-store"})
    if(!res.ok)return
    const [next,css]= (await res.text()).trim().split(":")
    if(!next||!css)return
    if(next!==code){
      const tabs=[...document.querySelectorAll('section[id] [role=tab][aria-selected=true]')].map(t=>[t.closest("section[id]").id,t.textContent])
      sessionStorage.setItem(key,JSON.stringify({tabs,y:scrollY}))
      location.reload()
      return
    }
    if(css!==style){
      const old=document.querySelector('link[rel=stylesheet][href*="Home.css"]')
      const link=old.cloneNode()
      link.href="./Home.css?v="+css
      link.onload=()=>{old.remove();style=css}
      link.onerror=()=>link.remove()
      old.after(link)
    }
  }catch{}
}
document.addEventListener("visibilitychange",check)
setInterval(check,1200)