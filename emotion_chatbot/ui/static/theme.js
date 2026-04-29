// Theme manager (safe to include on any page)
(function(){
  function applyTheme(theme){
    document.body.classList.remove('theme-light');
    if(theme === 'light') document.body.classList.add('theme-light');
  }

  function setThemeWithTransition(theme){
    document.body.classList.add('theme-transition');
    applyTheme(theme);
    window.setTimeout(()=>document.body.classList.remove('theme-transition'), 300);
  }

  let saved = null;
  try{ saved = localStorage.getItem('theme'); }catch(e){}
  const prefersLight = window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches;
  const initial = saved || (prefersLight ? 'light' : 'dark');
  setThemeWithTransition(initial);

  // Attach behavior to any theme-toggle button on the page
  document.addEventListener('click', (e)=>{
    const btn = e.target.closest && e.target.closest('#theme-toggle');
    if(!btn) return;
    const newTheme = document.body.classList.contains('theme-light') ? 'dark' : 'light';
    try{ localStorage.setItem('theme', newTheme); }catch(e){}
    setThemeWithTransition(newTheme);
    btn.textContent = newTheme === 'light' ? '🌞' : '🌙';
  });

  // Ensure toggle icon matches current theme for buttons already on page
  document.addEventListener('DOMContentLoaded', ()=>{
    const btn = document.getElementById('theme-toggle');
    if(btn) btn.textContent = document.body.classList.contains('theme-light') ? '🌞' : '🌙';
  });
})();
