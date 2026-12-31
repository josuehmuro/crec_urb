const $ = (id) => document.getElementById(id);
const OBSERVADOS = [2000, 2010, 2020, 2025];
const PREVISTOS = { 2030: 2020, 2035: 2025 }; // año previsto -> año del que parte
const ANIOS = [...OBSERVADOS, ...Object.keys(PREVISTOS).map(Number)];
const DENTRO = 1 << 6;

const numero = (x, d = 0) => x.toLocaleString("es-MX", { minimumFractionDigits: d, maximumFractionDigits: d });
const signo = (x, d) => (x > 0 ? "+" : x < 0 ? "−" : "") + numero(Math.abs(x), d);
const porciento = (x) => `${signo(x, Math.abs(x) < 10 ? 1 : 0)}%`;
const previsto = (a) => a in PREVISTOS;
const color = (nombre) => getComputedStyle(document.documentElement).getPropertyValue(nombre).trim();

let indice, ciudad, desde = 2010, hasta = 2020;
let capa, contornos, turno = 0;
const imagenes = new Map();

const mapa = L.map("mapa", { zoomControl: false, zoomSnap: 0.25 }).setView([23.6, -102.5], 5);
L.control.zoom({ position: "bottomright", zoomInTitle: "Acercar", zoomOutTitle: "Alejar" }).addTo(mapa);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 17,
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
}).addTo(mapa);
mapa.createPane("color"); // debajo del mapa, para que sus nombres y calles se lean sobre el color

// 2030 parte de los datos de 2020, así que no se puede comparar con 2025
const valido = (a, b) => a < b && b in ciudad.km2 && !(previsto(b) && a > PREVISTOS[b]);

function crearOpciones() {
  for (const [id, anios] of [["desde", OBSERVADOS], ["hasta", ANIOS.slice(1)]]) {
    for (const a of anios) {
      const label = document.createElement("label");
      const input = Object.assign(document.createElement("input"), { type: "radio", name: id, value: a });
      const span = document.createElement("span");
      span.textContent = a;
      if (previsto(a)) span.append(Object.assign(document.createElement("small"), { textContent: "previsto" }));
      label.append(input, span);
      $(id).append(label);
    }
  }
}

function opciones() {
  for (const input of document.querySelectorAll("fieldset input")) {
    const a = +input.value, inicio = input.name === "desde";
    input.checked = a === (inicio ? desde : hasta);
    input.disabled = inicio ? !ANIOS.some((b) => valido(a, b)) : !valido(desde, a);
  }
}

async function leerImagen(area) {
  if (!imagenes.has(area)) {
    const respuesta = await fetch(`mapas/${area}.png`);
    const foto = await createImageBitmap(await respuesta.blob(), { colorSpaceConversion: "none" });
    const lienzo = new OffscreenCanvas(foto.width, foto.height);
    const ctx = lienzo.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(foto, 0, 0);
    const rgba = ctx.getImageData(0, 0, foto.width, foto.height).data;
    const codigo = new Uint8Array(foto.width * foto.height);
    for (let i = 0; i < codigo.length; i++) codigo[i] = rgba[4 * i];
    imagenes.set(area, { ancho: foto.width, alto: foto.height, codigo });
  }
  return imagenes.get(area);
}

function rgb(hex) {
  return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
}

async function pintar() {
  const mio = ++turno;
  $("carga").hidden = imagenes.has(ciudad.area);
  const { ancho, alto, codigo } = await leerImagen(ciudad.area);
  if (mio !== turno) return;
  const a = 1 << ANIOS.indexOf(desde), b = 1 << ANIOS.indexOf(hasta);
  const base = rgb(color("--base")), nuevo = rgb(color("--nuevo"));
  const lienzo = document.createElement("canvas");
  Object.assign(lienzo, { width: ancho, height: alto });
  const ctx = lienzo.getContext("2d");
  const foto = ctx.createImageData(ancho, alto);
  for (let i = 0; i < codigo.length; i++) {
    const v = codigo[i];
    if (!(v & DENTRO)) continue;
    const c = v & a ? base : v & b ? nuevo : null;
    if (c) foto.data.set([...c, 255], 4 * i);
  }
  ctx.putImageData(foto, 0, 0);
  const blob = await new Promise((listo) => lienzo.toBlob(listo));
  if (mio !== turno) return;
  const anterior = capa;
  capa = L.imageOverlay(URL.createObjectURL(blob), indice.areas[ciudad.area].limites, { alt: "", pane: "color" }).addTo(mapa);
  capa.once("load", () => {
    if (anterior) {
      anterior.remove();
      URL.revokeObjectURL(anterior._url);
    }
    $("carga").hidden = true;
  });
}

async function ubicar() {
  const respuesta = await fetch(`mapas/${ciudad.area}.geojson`);
  const datos = await respuesta.json();
  contornos?.remove();
  contornos = L.geoJSON(datos, {
    interactive: false,
    style: (f) => ({
      fill: false,
      color: color("--tinta"),
      weight: f.properties.cve_loc === ciudad.cve ? 2 : 0.7,
      opacity: f.properties.cve_loc === ciudad.cve ? 0.9 : 0.4,
    }),
  }).addTo(mapa);
  contornos.eachLayer((c) => {
    if (c.feature.properties.cve_loc === ciudad.cve) mapa.fitBounds(c.getBounds().pad(0.15));
  });
}

function textos() {
  const k0 = ciudad.km2[desde], k1 = ciudad.km2[hasta], cambio = k1 - k0;
  $("cambio").textContent = `${signo(cambio, 1)} km²`;
  $("porcentaje").textContent = `(${porciento((100 * cambio) / k0)})`;
  $("frase").textContent = previsto(hasta)
    ? `Superficie que ${ciudad.nombre} sumaría entre ${desde} y ${hasta}, si su zona repite el ritmo de 2010 a 2020.`
    : `Superficie que sumó ${ciudad.nombre} entre ${desde} y ${hasta}.`;
  const p0 = ciudad.pob[desde], p1 = ciudad.pob[hasta];
  if (p1 === undefined) $("poblacion").textContent = `No hay estimación de población para ${hasta}.`;
  else if (!p0) $("poblacion").textContent = `Población en ${hasta}: ${numero(p1)}. Sin dato en ${desde}.`;
  else {
    const verbo = p1 < p0 ? "perdió" : "ganó";
    const cuantos = `${numero(Math.abs(p1 - p0))} habitantes (${porciento((100 * (p1 - p0)) / p0)})`;
    $("poblacion").textContent = `En población ${verbo} ${cuantos}${hasta === 2025 ? ", según una estimación." : "."}`;
  }
}

function grafica() {
  const svg = $("grafica"), ancho = svg.clientWidth, alto = 150, pie = 20, techo = 18;
  const anios = ANIOS.filter((a) => a in ciudad.km2);
  const tope = Math.max(...anios.map((a) => ciudad.km2[a]));
  const paso = ancho / anios.length, barra = Math.min(34, paso * 0.62);
  svg.setAttribute("viewBox", `0 0 ${ancho} ${alto}`);
  svg.innerHTML = `<defs><pattern id="trama" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
    <rect width="6" height="6" fill="var(--barra)" opacity=".45"/><path d="M0 0V6" stroke="var(--suave)" stroke-width="2"/></pattern></defs>`;
  for (const [i, a] of anios.entries()) {
    const h = (ciudad.km2[a] / tope) * (alto - pie - techo), x = i * paso + (paso - barra) / 2, y = alto - pie - h;
    const relleno = a === desde ? "var(--base)" : a === hasta ? "var(--nuevo)" : previsto(a) ? "url(#trama)" : "var(--barra)";
    const r = Math.min(4, h);
    svg.insertAdjacentHTML("beforeend", `
      <path fill="${relleno}" d="M${x} ${alto - pie}V${y + r}Q${x} ${y} ${x + r} ${y}H${x + barra - r}Q${x + barra} ${y} ${x + barra} ${y + r}V${alto - pie}Z">
        <title>${a}${previsto(a) ? " (previsto)" : ""}: ${numero(ciudad.km2[a], 1)} km²</title></path>
      <text class="valor" x="${x + barra / 2}" y="${y - 5}">${numero(ciudad.km2[a], tope < 100 ? 1 : 0)}</text>
      <text x="${x + barra / 2}" y="${alto - 5}">${a}</text>`);
  }
}

function tabla() {
  const filas = ANIOS.filter((a) => a in ciudad.km2).map((a) => {
    const km2 = ciudad.km2[a], pob = ciudad.pob[a];
    const celdas = [numero(km2, 1), pob ? numero(pob) : "–"];
    return `<tr><th scope="row">${a}${previsto(a) ? " (previsto)" : ""}</th>${celdas.map((c) => `<td>${c}</td>`).join("")}</tr>`;
  });
  $("tabla").innerHTML = `<thead><tr><th scope="col">Año</th><th scope="col">Construido (km²)</th>
    <th scope="col">Población</th></tr></thead><tbody>${filas.join("")}</tbody>`;
}

function confianza() {
  const c = indice.areas[ciudad.area].calidad;
  $("confianza").innerHTML = `
    <p>El modelo se probó con lo que pasó de 2010 a 2020. En esta zona obtuvo ${numero(c.modelo, 2)} de 1 al señalar dónde se
      construiría (PR-AUC). Elegir solo por cercanía a lo ya construido obtiene ${numero(c.distancia, 2)}, y al azar, ${numero(c.azar, 2)}.</p>
    <p>El modelo estima <b>dónde</b> se crece. <b>Cuánto</b> se crece es un supuesto: que cada zona repita su crecimiento de
      2010 a 2020.</p>
    <p>La superficie incluye lo construido hasta 5 km alrededor de la ciudad; si hay varias cerca, cada punto cuenta para la más
      próxima. La población es solo la de la ciudad.</p>
    <p>La población de 2025 es una estimación por muestreo. La superficie construida nunca disminuye en estos mapas; una ciudad
      que se encoge se nota en su población.</p>`;
}

function leyenda() {
  let nuevo = `Nuevo de ${desde} a ${hasta}`;
  if (previsto(hasta)) nuevo = desde < PREVISTOS[hasta] ? `${nuevo} (en parte previsto)` : `Previsto a ${hasta}`;
  const entradas = [["--base", `Construido en ${desde}`], ["--nuevo", nuevo]];
  $("leyenda").innerHTML = entradas.map(([c, t]) => `<li><i style="background:var(${c})"></i>${t}</li>`).join("");
}

function actualizar(mover) {
  if (!valido(desde, hasta)) hasta = ANIOS.find((b) => valido(desde, b));
  if (hasta === undefined) [desde, hasta] = [2010, 2020];
  opciones(); textos(); grafica(); tabla(); confianza(); leyenda(); pintar();
  if (mover) ubicar();
  history.replaceState(null, "", `#${ciudad.cve}-${desde}-${hasta}`);
}

function menu() {
  const grupos = Map.groupBy(indice.ciudades, (c) => c.entidad);
  for (const [entidad, ciudades] of grupos) {
    const grupo = Object.assign(document.createElement("optgroup"), { label: entidad });
    grupo.append(...ciudades.map((c) => new Option(c.nombre, c.cve)));
    $("ciudad").append(grupo);
  }
}

async function iniciar() {
  const respuesta = await fetch("mapas/indice.json");
  if (!respuesta.ok) throw new Error("sin datos");
  indice = await respuesta.json();
  menu();
  crearOpciones();
  const listas = Object.keys(indice.areas).length;
  if (listas < indice.areas_totales) {
    $("muestra").textContent = `Versión de muestra: ${listas} de ${indice.areas_totales} zonas, con un modelo preliminar.`;
    $("muestra").hidden = false;
  }
  const [cve, a, b] = location.hash.slice(1).split("-");
  ciudad = indice.ciudades.find((c) => c.cve === cve) ?? indice.ciudades.find((c) => c.cve === "320170001") ?? indice.ciudades[0];
  if (OBSERVADOS.includes(+a) && ANIOS.includes(+b)) [desde, hasta] = [+a, +b];
  $("ciudad").value = ciudad.cve;
  $("ciudad").addEventListener("change", (e) => {
    ciudad = indice.ciudades.find((c) => c.cve === e.target.value);
    actualizar(true);
  });
  $("desde").addEventListener("change", (e) => { desde = +e.target.value; actualizar(); });
  $("hasta").addEventListener("change", (e) => { hasta = +e.target.value; actualizar(); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => actualizar(true));
  addEventListener("resize", grafica);
  actualizar(true);
}

iniciar().catch(() => {
  $("muestra").textContent = "No se pudieron cargar los datos. Vuelve a intentarlo más tarde.";
  $("muestra").hidden = false;
});
