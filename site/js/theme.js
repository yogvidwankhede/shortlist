// Loaded in <head> so the saved theme applies before the page paints.
const root = document.documentElement;
let saved;
try { saved = localStorage.getItem('theme'); } catch { /* storage blocked */ }
root.dataset.theme = saved || 'light';

document.addEventListener('DOMContentLoaded', () => {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'theme';
  const paint = () => {
    const dark = root.dataset.theme === 'dark';
    button.textContent = dark ? 'Light' : 'Dark';
    button.setAttribute('aria-label', `Switch to ${button.textContent.toLowerCase()} theme`);
    document.querySelector('meta[name=theme-color]')?.setAttribute('content', dark ? '#121212' : '#f3ecdd');
  };
  button.onclick = () => {
    root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('theme', root.dataset.theme); } catch { /* storage blocked */ }
    paint();
  };
  paint();
  document.querySelector('header nav').append(button);
});
