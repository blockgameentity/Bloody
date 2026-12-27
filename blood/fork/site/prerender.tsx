import {renderToStaticMarkup} from "react-dom/server"
import {Home} from "./Home"

// Lines of code are blocks. Text readers need real line breaks between them.
export const html = () => renderToStaticMarkup(<div className="prerendered"><Home/></div>)
  .replace(/<span class="(?:source-row|start-line)">/g, "\n$&")
