// Both Krea and MOSS saved the same widget pair in 2.3. Only a fixed
// moss_image loader on this node's CLIP branch identifies a MOSS workflow.
const original = "ZImageNegPipPrompt";
const moss = "MOSSNegPipPrompt";

function migrateGraph(graph) {
    if (!Array.isArray(graph?.nodes) || !Array.isArray(graph.links)) return;
    const prompts = graph.nodes.filter(node => node?.type === original);
    if (!prompts.length) return;

    const nodes = new Map(graph.nodes.filter(Boolean).map(node => [String(node.id), node]));
    // Workflow 0.4 uses link tuples, workflow 1.0 uses objects.
    const sources = new Map();
    for (const link of graph.links) {
        if (!link) continue;
        const [id, source] = Array.isArray(link) ? link : [link.id, link.origin_id];
        sources.set(String(id), nodes.get(String(source)));
    }

    function hasMossLoader(prompt) {
        let input = prompt.inputs?.find(port => port.name === "clip");
        const seen = new Set();
        while (input?.link != null && !seen.has(input.link)) {
            seen.add(input.link);
            const source = sources.get(String(input.link));
            if (source?.type === "CLIPLoader") {
                if (source.inputs?.some(port => port.name === "type" && port.link != null)) return false;
                const values = source.widgets_values;
                return (Array.isArray(values) ? values[1] : values?.type) === "moss_image";
            }
            if (source?.type === "Reroute") {
                input = source.inputs?.[0];
            } else if (source?.type === "LoraLoader") {
                input = source.inputs?.find(port => port.name === "clip");
            } else {
                return false;
            }
        }
        return false;
    }

    for (const node of prompts) {
        if (!hasMossLoader(node)) continue;
        // The socket order and both widget keys/positions match the 2.3 node.
        node.type = moss;
        if (node.properties?.["Node name for S&R"] === original) {
            node.properties["Node name for S&R"] = moss;
        }
    }
}

export function migrateMossPrompts(workflow) {
    migrateGraph(workflow);
    const subgraphs = workflow?.definitions?.subgraphs;
    if (Array.isArray(subgraphs)) subgraphs.forEach(migrateGraph);
}
