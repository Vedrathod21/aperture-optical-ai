# Contributing Guidelines

Thank you for your interest in contributing to **Aperture — Optical AI Platform (Cloud Dynasty)**!

## How to Contribute

1. Fork the repository.
2. Clone your fork.
3. Create a new branch.
4. Make your changes.
5. Test your changes.
6. Commit your changes.
7. Open a Pull Request.

### Recommended Verification Commands

Before opening a Pull Request, confirm all checks pass:

```bash
npm run lint    # TypeScript type-check (tsc --noEmit)
npm run build   # Vite production bundle
npx tsx -e 'import { runOpticalEncoderTests } from "./server/experiment.ts"; console.log(runOpticalEncoderTests());'
```

## Code Guidelines

- Write clean and readable code.
- Follow existing coding conventions.
- Add comments where necessary.
- Update documentation when needed.
- Test before submitting changes.
- Preserve existing baseline behaviors and keep simulation metrics honest and reproducible (never hardcode or fabricate accuracy, PSNR, or energy claims).
- Respect Cloud Dynasty design tokens in `src/index.css` and accessibility defaults (`prefers-reduced-motion`, WCAG AA contrast, safe Canvas decoding for uploaded images).

## Reporting Issues

Use GitHub Issues to report bugs or suggest features. For bugs, please use the template at [`.github/ISSUE_TEMPLATE/bug_report.md`](./.github/ISSUE_TEMPLATE/bug_report.md).

Thank you for helping improve this project!
