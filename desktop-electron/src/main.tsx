import { createRoot } from "react-dom/client";
import { Workbench } from "./workbench";
import "./styles.css";

const appearance = new URLSearchParams(location.search).get("appearance");
document.documentElement.dataset.theme = appearance === "dark" ? "dark" : "light";
createRoot(document.getElementById("root")!).render(<Workbench />);
