---
description: Deploy Cinema Studio to Vercel production
---

# Deploy to Vercel

## Prerequisites
- Vercel CLI installed globally (`npm install -g vercel`)
- Vercel Token: `$VERCEL_TOKEN`
- Production URL: `https://cinemastudio.vercel.app`
- Project name on Vercel: `ionic-asteroid`

## Versioning Rules (MANDATORY)

### Version Location
- File: `components/common/Header.tsx` line ~39
- Format: `V{major}.{minor}_local` (local) or `V{major}` (production)

### When to bump version
1. **Local changes** (code edits, bug fixes, prompt optimization):
   - Bump MINOR: `V6.2_local` → `V6.3_local` → `V6.4_local` → ...
   - Do this EVERY time code is modified locally
2. **Production deploy** (mainnet):
   - Bump MAJOR: `V6` → `V7` → `V8` → ...
   - Remove `_local` suffix and reset minor
   - Example: `V6.5_local` deploys as `V7`, next local edit becomes `V7.1_local`

### Current Version
- Local: `V7.1_local`
- Last Production: `V7`

## Steps

// turbo-all

1. Bump version in `components/common/Header.tsx`:
   - Change `V{current}_local` to `V{next_major}` (e.g. `V6.3_local` → `V7`)
   - Update "Current Version" section above

2. Build production bundle
```
npm run build
```

3. Deploy to Vercel production
```
vercel deploy --prod --yes --token=$VERCEL_TOKEN
```

4. Alias to cinemastudio.vercel.app (use the deployment URL from step 3)
```
vercel alias set <DEPLOYMENT_URL> cinemastudio.vercel.app --token=$VERCEL_TOKEN
```

5. Verify deployment is live by opening `https://cinemastudio.vercel.app`

6. After deploy, set version back to local for next dev cycle:
   - Change `V{major}` to `V{major}.1_local` (e.g. `V7` → `V7.1_local`)

## Environment Variables (already configured on Vercel)
- `VITE_SUPABASE_URL` = `https://tskccpvdcoacsskxrise.supabase.co`
- `VITE_SUPABASE_ANON_KEY` = (JWT token, already set)

## Notes
- `.vercelignore` excludes `node_modules`, `*.zip`, `*.log`, `.env.local`
- If env vars need updating: `vercel env add <KEY> production --token=...`
- Old alias `ionic-asteroid.vercel.app` has been removed
