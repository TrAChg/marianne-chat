import js from "@eslint/js";
import globals from "globals";
import reactHooks from "eslint-plugin-react-hooks";
import reactRefresh from "eslint-plugin-react-refresh";
import tseslint from "typescript-eslint";

const FETCH_BAN_MESSAGE =
  "Use src/lib/api.ts instead of calling fetch() directly in App, components, or hooks.";
const APP_IMPORT_GROUPS = ["**/App", "**/App.*"];
const COMPONENTS_IMPORT_GROUPS = ["**/components/**", "**/components"];
const HOOKS_IMPORT_GROUPS = ["**/hooks/**", "**/hooks"];
const LIB_IMPORT_GROUPS = ["**/lib/**", "**/lib"];

export default tseslint.config(
  { ignores: ["dist", "node_modules"] },
  {
    extends: [js.configs.recommended, ...tseslint.configs.recommended],
    files: ["**/*.{ts,tsx}"],
    languageOptions: {
      ecmaVersion: 2022,
      globals: globals.browser,
    },
    plugins: {
      "react-hooks": reactHooks,
      "react-refresh": reactRefresh,
    },
    rules: {
      ...reactHooks.configs.recommended.rules,
      "react-refresh/only-export-components": ["warn", { allowConstantExport: true }],
    },
  },
  {
    files: ["src/App.tsx", "src/components/**/*.{ts,tsx}", "src/hooks/**/*.{ts,tsx}"],
    rules: {
      "no-restricted-globals": [
        "error",
        {
          name: "fetch",
          message: FETCH_BAN_MESSAGE,
        },
      ],
      "no-restricted-properties": [
        "error",
        {
          object: "window",
          property: "fetch",
          message: FETCH_BAN_MESSAGE,
        },
        {
          object: "globalThis",
          property: "fetch",
          message: FETCH_BAN_MESSAGE,
        },
        {
          object: "self",
          property: "fetch",
          message: FETCH_BAN_MESSAGE,
        },
      ],
    },
  },
  {
    files: ["src/types/**/*.{ts,tsx}"],
    rules: {
      "no-restricted-imports": [
        "error",
        {
          patterns: [
            {
              group: [
                ...LIB_IMPORT_GROUPS,
                ...HOOKS_IMPORT_GROUPS,
                ...COMPONENTS_IMPORT_GROUPS,
                ...APP_IMPORT_GROUPS,
              ],
              message: "src/types/** must not import from lib, hooks, components, or App.",
            },
          ],
        },
      ],
    },
  },
  {
    files: ["src/lib/**/*.{ts,tsx}"],
    rules: {
      "no-restricted-imports": [
        "error",
        {
          patterns: [
            {
              group: [...HOOKS_IMPORT_GROUPS, ...COMPONENTS_IMPORT_GROUPS, ...APP_IMPORT_GROUPS],
              message: "src/lib/** must not import from hooks, components, or App.",
            },
          ],
        },
      ],
    },
  },
  {
    files: ["src/hooks/**/*.{ts,tsx}"],
    rules: {
      "no-restricted-imports": [
        "error",
        {
          patterns: [
            {
              group: [...COMPONENTS_IMPORT_GROUPS, ...APP_IMPORT_GROUPS],
              message: "src/hooks/** must not import from components or App.",
            },
          ],
        },
      ],
    },
  },
  {
    files: ["src/components/**/*.{ts,tsx}"],
    rules: {
      "no-restricted-imports": [
        "error",
        {
          patterns: [
            {
              group: [...APP_IMPORT_GROUPS],
              message: "src/components/** must not import from App.",
            },
          ],
        },
      ],
    },
  }
);
