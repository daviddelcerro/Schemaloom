/** @type {import('tailwindcss').Config} */
// Utility classes are mapped onto the CSS custom properties defined in src/index.css, so
// the design-system tokens live in exactly one place. Use semantic names (canvas/surface/
// ink/line/accent) rather than raw colours; a new colour means adding a token first.
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "var(--bg-canvas)",
        surface: {
          DEFAULT: "var(--bg-surface)",
          raised: "var(--bg-surface-raised)",
          selected: "var(--bg-surface-selected)",
          inset: "var(--bg-inset)",
        },
        line: {
          DEFAULT: "var(--border-default)",
          strong: "var(--border-strong)",
          focus: "var(--border-focus)",
          selected: "var(--border-selected)",
          divider: "var(--border-divider)",
        },
        ink: {
          primary: "var(--text-primary)",
          secondary: "var(--text-secondary)",
          tertiary: "var(--text-tertiary)",
          code: "var(--text-code)",
          "on-accent": "var(--text-on-accent)",
        },
        accent: {
          DEFAULT: "var(--accent)",
          hover: "var(--accent-hover)",
          light: "var(--accent-light)",
          muted: "var(--accent-muted)",
        },
        success: {
          DEFAULT: "var(--success)",
          muted: "var(--success-muted)",
          border: "var(--success-border)",
          surface: "var(--success-surface)",
        },
        warning: {
          DEFAULT: "var(--warning)",
          muted: "var(--warning-muted)",
        },
        error: {
          DEFAULT: "var(--error)",
          muted: "var(--error-muted)",
        },
        info: "var(--info)",
        type: {
          faker: "var(--type-faker)",
          "faker-bg": "var(--type-faker-bg)",
          rule: "var(--type-rule)",
          "rule-bg": "var(--type-rule-bg)",
          llm: "var(--type-llm)",
          "llm-bg": "var(--type-llm-bg)",
        },
      },
      fontFamily: {
        // Serif is for titles only (wordmark, lane headings); mono for anything naming
        // something in the schema/data domain.
        serif: ["Newsreader", "ui-serif", "serif"],
        sans: ["'IBM Plex Sans'", "system-ui", "sans-serif"],
        mono: ["'IBM Plex Mono'", "ui-monospace", "monospace"],
      },
      fontSize: {
        // Named to the SKILL.md type scale so components use roles, not arbitrary sizes.
        caption: ["12px", "16px"],
        body: ["14px", "20px"],
        heading: ["15px", "22px"],
        title: ["21px", "28px"],
        code: ["13px", "20px"],
      },
      borderRadius: {
        // The design's radius ladder: badges 6 · inputs/buttons 8 · cards 14.
        DEFAULT: "6px",
        md: "8px",
        lg: "14px",
      },
      borderColor: {
        DEFAULT: "var(--border-default)",
      },
      maxWidth: {
        workbench: "1680px",
      },
    },
  },
  plugins: [],
};
