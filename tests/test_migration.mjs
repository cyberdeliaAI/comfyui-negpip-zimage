import assert from "node:assert/strict";
import test from "node:test";
import { migrateMossPrompts } from "../web/migrate.js";

function graph(type = "moss_image") {
    return {
        nodes: [
            { id: 1, type: "CLIPLoader", widgets_values: ["encoder.safetensors", type, "default"] },
            {
                id: 2, type: "ZImageNegPipPrompt", title: "My prompt",
                inputs: [{ name: "model", link: 7 }, { name: "clip", link: 4 }],
                widgets_values: [true, 0],
                properties: { "Node name for S&R": "ZImageNegPipPrompt", other: 42 },
            },
        ],
        links: [[4, 1, 0, 2, 1, "CLIP"]],
    };
}

test("preserves links, labels, position and non-default settings on repeated loads", () => {
    const data = graph();
    const expected = structuredClone(data);
    expected.nodes[1].type = "MOSSNegPipPrompt";
    expected.nodes[1].properties["Node name for S&R"] = "MOSSNegPipPrompt";
    migrateMossPrompts(data);
    migrateMossPrompts(data);
    assert.deepEqual(data, expected);
});

test("uses each prompt's own CLIP branch even in mixed workflows", () => {
    const data = graph();
    data.nodes.push(
        { id: 3, type: "CLIPLoader", widgets_values: ["foo", "krea2"] },
        { id: 4, type: "ZImageNegPipPrompt", title: "MOSS", inputs: [{name:"clip",link:8}], widgets_values:[true, 0] },
    );
    data.links.push([8, 3, 0, 4, 0, "CLIP"]);
    const krea = structuredClone(data.nodes[3]);
    migrateMossPrompts(data);
    assert.deepEqual(data.nodes[3], krea);
    assert.equal(data.nodes[1].type, "MOSSNegPipPrompt");
});

test("supports reroutes, LoRA loaders, named widgets and subgraph link objects", () => {
    const sub = graph();
    sub.nodes[0].widgets_values = { type: "moss_image" };
    sub.nodes.push(
        { id: 3, type: "Reroute", inputs: [{ link: 5 }] },
        { id: 4, type: "LoraLoader", inputs: [{name:"model",link:9}, {name:"clip",link:6}] },
    );
    sub.links = [{id:4,origin_id:3}, {id:5,origin_id:4}, {id:6,origin_id:"1"}];
    const root = graph("krea2");
    root.definitions = { subgraphs: [sub] };
    migrateMossPrompts(root);
    assert.equal(sub.nodes[1].type, "MOSSNegPipPrompt");
    assert.equal(root.nodes[1].type, "ZImageNegPipPrompt");
});

test("never guesses with disconnected, dynamic, unknown or cyclic inputs", () => {
    const graphs = [graph(), graph(), graph(), graph()];
    graphs[0].links = [];
    graphs[1].nodes[0].inputs = [{name:"type",link:10}];
    graphs[2].nodes[0].type = "OtherLoader";
    graphs[3].nodes[0] = { id:1, type:"Reroute", inputs:[{link:4}] };
    for (const data of graphs) {
        const original = structuredClone(data);
        migrateMossPrompts(data);
        assert.deepEqual(data, original);
    }
});
