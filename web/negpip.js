import { app } from "../../scripts/app.js";
import { migrateMossPrompts } from "./migrate.js";

app.registerExtension({
    name: "cyberdelia.NegPiP.MossWorkflows",
    beforeConfigureGraph(workflow) {
        migrateMossPrompts(workflow);
    },
});
