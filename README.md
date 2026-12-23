# 学习笔记 / Learning Notes

A lightweight Jekyll-based learning-notes blog for GitHub Pages. The two public course indexes start empty:

- `/rl/` — OpenAI Spinning Up
- `/cs336/` — Stanford CS336

## Content

Only publish reviewed, public-ready notes. Private calendars, check-in links, personal feedback, and other private data must not be included. Keep unreviewed drafts out of the public repository itself.

When ready to publish a post, use Jekyll's `_posts/YYYY-MM-DD-slug.md` convention. The course listing recognizes `course: rl` or `course: cs336`, and the post layout uses `title`, `date`, optional `lesson` and `kind` and `tags`. Set `draft: false` for an approved public post. A draft flag does not make a commit to a public repository private.

Keep the post's images in `assets/img/` and use the site's relative URL filter when linking them. The site uses local CSS and no third-party scripts or fonts.

## Structure

- `index.html`: home and course directory
- `rl/index.html`, `cs336/index.html`: course archives
- `_layouts/`, `_includes/`: shared templates
- `assets/css/style.css`: responsive theme

The previous main branch snapshot remains preserved in Git history and the backup branch.
