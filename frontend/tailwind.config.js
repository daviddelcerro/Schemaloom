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
          inset: "var(--bg-inset)",
        },
        line: {
          DEFAULT: "var(--border-default)",
          strong: "var(--border-strong)",
          focus: "var(--border-focus)",
        },
        ink: {
          primary: "var(--text-primary)",
          secondary: "var(--text-secondary)",
          tertiary: "var(--text-tertiary)",
          "on-accent": "var(--text-on-accent)",
        },
        accent: {
          DEFAULT: "var(--accent)",
          hover: "var(--accent-hover)",
          muted: "var(--accent-muted)",
        },
        success: {
          DEFAULT: "var(--success)",
          muted: "var(--success-muted)",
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
          rule: "var(--type-rule)",
          llm: "var(--type-llm)",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        mono: ["'JetBrains Mono'", "ui-monospace", "monospace"],
      },
      fontSize: {
        // Named to the SKILL.md type scale so components use roles, not arbitrary sizes.
        caption: ["12px", "16px"],
        body: ["14px", "20px"],
        heading: ["15px", "22px"],
        title: ["20px", "28px"],
        code: ["13px", "20px"],
      },
      borderColor: {
        DEFAULT: "var(--border-default)",
      },
    },
  },
  plugins: [],
};
