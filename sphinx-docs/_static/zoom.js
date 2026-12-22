// Click a figure marked pr-zoom to see it enlarged over the page;
// click again or press Escape to close.
document.addEventListener('click', (event) => {
  const open = document.querySelector('.pr-zoom-overlay');
  if (open) {
    open.remove();
    return;
  }
  const image = event.target.closest('img.pr-zoom');
  if (!image) return;
  const overlay = document.createElement('div');
  overlay.className = 'pr-zoom-overlay';
  const large = document.createElement('img');
  large.src = image.currentSrc || image.src;
  large.alt = image.alt;
  overlay.appendChild(large);
  document.body.appendChild(overlay);
});

document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') document.querySelector('.pr-zoom-overlay')?.remove();
});
