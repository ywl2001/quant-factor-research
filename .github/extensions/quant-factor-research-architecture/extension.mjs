import { createServer } from "node:http";
import { CanvasError, createCanvas, joinSession } from "@github/copilot-sdk/extension";
import declaration from "./extension.json" with { type: "json" };
import diagramData from "./diagram.json" with { type: "json" };
import { renderDiagramPage } from "./diagram-page.mjs";

const instances = new Map();

function validateDiagram(input) {
    if (!input || typeof input !== "object" || Array.isArray(input)) {
        throw new CanvasError("INVALID_INPUT", "Diagram input must be an object.");
    }

    const { projectName, summary, nodes, edges } = input;
    if (typeof projectName !== "string" || projectName.length < 1 || projectName.length > 80) {
        throw new CanvasError("INVALID_INPUT", "projectName must be a string of 1 to 80 characters.");
    }
    if (typeof summary !== "string" || summary.length < 1 || summary.length > 180) {
        throw new CanvasError("INVALID_INPUT", "summary must be a string of 1 to 180 characters.");
    }
    if (!Array.isArray(nodes) || nodes.length < 2 || nodes.length > 32) {
        throw new CanvasError("INVALID_INPUT", "nodes must contain between 2 and 32 entries.");
    }
    if (!Array.isArray(edges) || edges.length < 1 || edges.length > 64) {
        throw new CanvasError("INVALID_INPUT", "edges must contain between 1 and 64 entries.");
    }

    const ids = new Set();
    const normalizedNodes = nodes.map((node) => {
        if (!node || typeof node !== "object" || Array.isArray(node)) {
            throw new CanvasError("INVALID_INPUT", "Each node must be an object.");
        }
        const { id, title, detail, group, x, y, lesson } = node;
        if (typeof id !== "string" || !/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,40}$/.test(id) || ids.has(id)) {
            throw new CanvasError("INVALID_INPUT", "Node IDs must be unique and use letters, numbers, underscores, or hyphens.");
        }
        if (typeof title !== "string" || title.length < 1 || title.length > 64
            || typeof detail !== "string" || detail.length < 1 || detail.length > 400
            || typeof group !== "string" || group.length < 1 || group.length > 32) {
            throw new CanvasError("INVALID_INPUT", "Node title, detail, or group has an invalid length.");
        }
        const lessonFields = ["input", "process", "output", "meaning", "next", "insight"];
        if (!lesson || typeof lesson !== "object" || Array.isArray(lesson)
            || lessonFields.some((field) => typeof lesson[field] !== "string"
                || lesson[field].length < 1 || lesson[field].length > 260)) {
            throw new CanvasError("INVALID_INPUT", "Each node needs short input, process, output, meaning, next, and insight explanations.");
        }
        if (!Number.isFinite(x) || x < 10 || x > 90 || !Number.isFinite(y) || y < 10 || y > 90) {
            throw new CanvasError("INVALID_INPUT", "Node x and y positions must be between 10 and 90.");
        }
        ids.add(id);
        return { id, title, detail, group, x, y, lesson };
    });

    const edgeKeys = new Set();
    const normalizedEdges = edges.map((edge) => {
        if (!edge || typeof edge !== "object" || Array.isArray(edge)
            || !ids.has(edge.source) || !ids.has(edge.target) || edge.source === edge.target) {
            throw new CanvasError("INVALID_INPUT", "Each edge must connect two different existing node IDs.");
        }
        const key = `${edge.source}\u0000${edge.target}`;
        if (edgeKeys.has(key)) {
            throw new CanvasError("INVALID_INPUT", "Duplicate edges are not allowed.");
        }
        edgeKeys.add(key);
        return { source: edge.source, target: edge.target };
    });

    return { projectName, summary, nodes: normalizedNodes, edges: normalizedEdges };
}

function setHeaders(response, contentType) {
    response.setHeader("Content-Type", contentType);
    response.setHeader("X-Content-Type-Options", "nosniff");
    response.setHeader(
        "Content-Security-Policy",
        "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    );
    response.setHeader("Cache-Control", "no-store");
}

async function startServer(diagram) {
    const entry = { diagram, server: null, url: null };
    const server = createServer((request, response) => {
        if (request.method !== "GET") {
            response.writeHead(405, { Allow: "GET" });
            response.end("Method not allowed");
            return;
        }

        const pathname = (request.url || "/").split("?")[0];
        if (pathname === "/") {
            setHeaders(response, "text/html; charset=utf-8");
            response.end(renderDiagramPage());
            return;
        }
        if (pathname === "/diagram.json") {
            setHeaders(response, "application/json; charset=utf-8");
            response.end(JSON.stringify(entry.diagram));
            return;
        }

        response.writeHead(404);
        response.end("Not found");
    });

    await new Promise((resolve, reject) => {
        const onError = (error) => {
            server.off("listening", onListening);
            reject(error);
        };
        const onListening = () => {
            server.off("error", onError);
            resolve();
        };
        server.once("error", onError);
        server.once("listening", onListening);
        server.listen(0, "127.0.0.1");
    });

    const address = server.address();
    if (!address || typeof address === "string") {
        await new Promise((resolve) => server.close(resolve));
        throw new Error("The local canvas server did not receive a TCP address.");
    }
    entry.server = server;
    entry.url = `http://127.0.0.1:${address.port}/`;
    return entry;
}

async function openCanvas({ instanceId }) {
    const diagram = validateDiagram(diagramData);
    let pending = instances.get(instanceId);

    if (!pending) {
        pending = startServer(diagram);
        instances.set(instanceId, pending);
    }

    try {
        const entry = await pending;
        entry.diagram = diagram;
        instances.set(instanceId, entry);
        return { title: `${diagram.projectName} 架構流程圖`, url: entry.url };
    } catch (error) {
        if (instances.get(instanceId) === pending) {
            instances.delete(instanceId);
        }
        throw new CanvasError("SERVER_START_FAILED", `Unable to start the local diagram server: ${error.message}`);
    }
}

async function closeCanvas({ instanceId }) {
    const pending = instances.get(instanceId);
    if (!pending) {
        return;
    }
    instances.delete(instanceId);

    const entry = await pending;
    await new Promise((resolve, reject) => {
        entry.server.close((error) => error ? reject(error) : resolve());
    });
}

await joinSession({
    canvases: {
        definitions: declaration.canvases.map((canvas) => createCanvas({
            ...canvas,
            open: openCanvas,
            onClose: closeCanvas,
        })),
    },
});
