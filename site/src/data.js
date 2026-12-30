// Weeks are Markdown files in src/content/weeks, ordered by their `week` number.
export const weeks = Object.values(import.meta.glob('./content/weeks/*.md', {eager: true}))
  .map(m => ({...m.frontmatter, Content: m.Content}))
  .sort((a, b) => a.week - b.week)
export const base = import.meta.env.BASE_URL.replace(/\/?$/, '/')
export const repo = 'https://github.com/astraspeed/mini-vllm-cpp'
