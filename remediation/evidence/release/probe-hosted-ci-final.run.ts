import { githubApp } from "@boxd/run";

const revision = "6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d";
try {
  const gh = await githubApp.client();
  const result = await gh.rest.actions.listWorkflowRunsForRepo({
    owner: "MosetiReagan",
    repo: "local_ai",
    head_sha: revision,
    per_page: 10,
  });
  console.log(JSON.stringify({
    revision,
    total_count: result.data.total_count,
    runs: result.data.workflow_runs.map(r => ({
      id: r.id,
      name: r.name,
      head_sha: r.head_sha,
      status: r.status,
      conclusion: r.conclusion,
      html_url: r.html_url,
    })),
  }, null, 2));
} catch (error) {
  const detail = error instanceof Error ? error.message : "GitHub App probe failed";
  console.error(detail.replace(/(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]+/g, "<credential omitted>"));
  process.exitCode = 1;
}
