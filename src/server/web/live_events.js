// Connection to the app and life of an overlay page. Included by the pages with live data.

let pageClosed = false;
// False while the page is hidden, and for good once it is closed.
const pageActive = () => !pageClosed && !document.hidden;

// Calls start() and stop() as the page is shown and hidden, also when the browser keeps the page and
// shows it again later (back/forward cache), and online() when the network is back.
function watchPage({ start, stop, online }) {
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
    else start();
  });
  window.addEventListener("pagehide", (ev) => {
    if (!ev.persisted) pageClosed = true;
    stop();
  });
  window.addEventListener("pageshow", (ev) => {
    if (ev.persisted && pageActive()) start();
  });
  window.addEventListener("online", () => {
    if (pageActive()) online();
  });
}

// Server-sent events of one address. Reconnects after 500 ms, doubling up to 5 s until a connection
// opens. onState gets the parsed states; onError is called when the connection breaks.
function createEventStream(url, { onOpen = () => {}, onState, onError = () => {} }) {
  const FIRST_DELAY_MS = 500, MAX_DELAY_MS = 5000;
  let source = null;
  let retryTimer = null;
  let delayMs = FIRST_DELAY_MS;

  function disconnect() {
    clearTimeout(retryTimer);
    if (source) source.close();
    source = null;
  }

  function open() {
    if (!pageActive()) return;
    disconnect();
    const src = new EventSource(url);
    source = src;
    // Events that were queued before close() can still arrive.
    src.onopen = () => {
      if (source !== src) return;
      delayMs = FIRST_DELAY_MS;
      onOpen();
    };
    src.onmessage = (ev) => {
      if (source !== src) return;
      try { onState(JSON.parse(ev.data)); } catch {}
    };
    src.onerror = () => {
      if (source !== src) return;
      disconnect();
      onError();
      retryTimer = setTimeout(open, delayMs);
      delayMs = Math.min(MAX_DELAY_MS, delayMs * 2);
    };
  }

  return {
    disconnect,
    connect() {
      delayMs = FIRST_DELAY_MS;
      open();
    },
    // For when the network is back: no need to wait for the next attempt.
    retryNow() {
      delayMs = FIRST_DELAY_MS;
      if (!source) open();
    }
  };
}
