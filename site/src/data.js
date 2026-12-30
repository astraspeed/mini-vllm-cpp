// Weeks are Markdown files in src/content/weeks, ordered by their `week` number.
// The course is split into five phases; each has an accent colour used across the site.
export const phases = [
  {key: 'found', name: 'Foundations', weeks: [1, 3], color: '#ffd34d', blurb: 'Read a model: inference, weights and tokens.'},
  {key: 'cuda', name: 'CUDA kernels', weeks: [4, 8], color: '#2ee6f0', blurb: 'From your first kernel to tensor cores and attention.'},
  {key: 'model', name: 'First model', weeks: [9, 9], color: '#a98bff', blurb: 'Wire it together and match HuggingFace.'},
  {key: 'serve', name: 'Serving', weeks: [10, 13], color: '#5ef2a0', blurb: 'Paged KV cache, scheduling, caching, graphs.'},
  {key: 'cap', name: 'Capstone', weeks: [14, 15], color: '#ff8f5e', blurb: 'Moonlight-16B and latent attention.'},
]
export const phaseOf = week => phases.find(p => week >= p.weeks[0] && week <= p.weeks[1])

export const weeks = Object.values(import.meta.glob('./content/weeks/*.md', {eager: true}))
  .map(m => {
    const fm = m.frontmatter
    const words = (m.rawContent?.() ?? '').split(/\s+/).length
    return {...fm, Content: m.Content, headings: m.getHeadings(), minutes: Math.max(5, Math.round(words / 150)), phase: phaseOf(fm.week)}
  })
  .sort((a, b) => a.week - b.week)
export const base = import.meta.env.BASE_URL.replace(/\/?$/, '/')
export const repo = 'https://github.com/astraspeed/mini-vllm-cpp'
