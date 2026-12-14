# Open sign-up, isolated workspaces

Anyone can sign up with an email link or Google, with no invitation. A new login gets its own empty workspace and sees nothing else until an Admin of another workspace adds it as a member. We chose this over invite-only so outside users are a feature from day one, and over open access because the platform holds camera video of private spaces and can queue work for real arms. Login is handled by Supabase behind an interface of our own, so another provider (Clerk, for one) is an adapter, not a rewrite.
