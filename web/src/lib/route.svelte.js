// Hash router: #/julgar/<task>, #/modelos/<tab>, #/numeros, #/bancada/<tab>
export const route = $state({ view: "julgar", arg: "" });

function parse() {
  const [, view = "julgar", arg = ""] = (window.location.hash || "#/julgar").split("/");
  route.view = ["julgar", "modelos", "numeros", "bancada"].includes(view) ? view : "julgar";
  route.arg = decodeURIComponent(arg || "");
}

parse();
window.addEventListener("hashchange", parse);

export function go(view, arg = "") {
  const h = `#/${view}${arg ? "/" + encodeURIComponent(arg) : ""}`;
  if (window.location.hash !== h) window.location.hash = h;
}
